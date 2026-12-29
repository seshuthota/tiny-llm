"""Phase 3 interpretability suite for Maritime TinyLM v1.

Runs across all developmental checkpoints:
  - validation loss / perplexity on val.bin
  - 200-pair narrative diagnostic accuracy & logit_diff (clean + corrupted, by category)
  - previous-token head scores, induction head scores
  - logit-lens curves across layers 0..7
  - entity/pronoun attention probe and attention-sink probe
  - fixed-prompt generations at selected milestones

Deep analyses on the final 100M checkpoint:
  - Experiment A: MLP neuron atlas across val.bin + dead-neuron audit
  - Experiment B: attention head taxonomy + emergence curves
  - Experiment C: 8x8 activation-patching head grid, MLP layer patching curve,
    and zero/mean ablations of top causal heads

All deliverables are written under results/ (JSON/JSONL/text/figures).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tokenizers import Tokenizer

from data.dataset import MemmapDataset
from model.config import ModelConfig
from model.transformer import TinyLM
from training.checkpoint import load_developmental_checkpoint

CATEGORIES = [
    "entity_tracking",
    "pronoun_resolution",
    "causal_continuation",
    "narrative_consistency",
]

FIXED_PROMPTS = [
    "Once upon a time, there was a little fox who lived in a forest",
    "The little girl found a shiny key on the path.",
]

GEN_MILESTONES = [0, 6_000_000, 25_000_000, 50_000_000, 100_000_000]


def jdump(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def arr(x: torch.Tensor) -> list:
    return x.detach().cpu().numpy().tolist()


def clean_text(tok: Tokenizer, ids: list[int]) -> str:
    text = tok.decode(ids, skip_special_tokens=False)
    return text.replace("<|endoftext|>", " ⏎ ")


def tokenize_no_special(tok: Tokenizer, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False).ids


def pad_batch(
    id_lists: list[list[int]], pad_id: int = 0, max_len: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(x) for x in id_lists], dtype=torch.long)
    if max_len is None:
        max_len = int(lengths.max().item())
    padded = torch.full((len(id_lists), max_len), pad_id, dtype=torch.long)
    for i, ids in enumerate(id_lists):
        padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return padded, lengths


def gather_last_logits(logits: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    b = logits.size(0)
    idx = torch.arange(b, device=logits.device)
    return logits[idx, lengths - 1, :]


@torch.no_grad()
def run_batched_ids(
    model: TinyLM,
    padded: torch.Tensor,
    lengths: torch.Tensor,
    cache: dict[str, torch.Tensor] | None = None,
    hooks: dict | None = None,
    doc_masking: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None, torch.Tensor]:
    logits, _ = model(padded, doc_masking=doc_masking, cache=cache, hooks=hooks)
    last = gather_last_logits(logits, lengths)
    del logits
    return last, cache, lengths


def diagnostic_metrics(
    last_logits: torch.Tensor,
    pairs: list[dict],
) -> dict:
    target_ids = torch.tensor([p["target_id"] for p in pairs], dtype=torch.long)
    distractor_ids = torch.tensor([p["distractor_id"] for p in pairs], dtype=torch.long)
    target_logits = last_logits[torch.arange(len(pairs)), target_ids]
    distractor_logits = last_logits[torch.arange(len(pairs)), distractor_ids]
    diffs = (target_logits - distractor_logits).double()
    correct = (diffs > 0).double()

    out: dict = {
        "accuracy": float(correct.mean().item()),
        "mean_logit_diff": float(diffs.mean().item()),
        "n_pairs": len(pairs),
        "by_category": {},
    }
    for cat in CATEGORIES:
        idx = [i for i, p in enumerate(pairs) if p["category"] == cat]
        if not idx:
            continue
        idx_t = torch.tensor(idx, dtype=torch.long)
        out["by_category"][cat] = {
            "accuracy": float(correct[idx_t].mean().item()),
            "mean_logit_diff": float(diffs[idx_t].mean().item()),
            "n_pairs": len(idx),
        }
    return out


@torch.no_grad()
def eval_val_loss(
    model: TinyLM,
    val_ds: MemmapDataset,
    micro_bs: int = 16,
    num_batches: int = 32,
) -> tuple[float, float]:
    model.eval()
    losses = []
    for i in range(num_batches):
        x, y = val_ds.get_batch_by_index(i * micro_bs, micro_bs)
        _, loss = model(x, targets=y, doc_masking=True)
        losses.append(float(loss.item()))
    mean_loss = float(np.mean(losses))
    return mean_loss, float(math.exp(min(mean_loss, 50.0)))


@torch.no_grad()
def compute_entity_pronoun_and_sink_scores(
    model: TinyLM,
    clean_pairs: list[dict],
    clean_token_ids: list[list[int]],
    clean_cache: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Entity/pronoun probe: final-token attention to earlier target-bearing tokens.

    For entity_tracking and pronoun_resolution pairs, sums attention from the final
    query position to all earlier prompt positions whose token id equals the pair's
    target_id. If the target token does not occur earlier in the prompt (common for
    pronoun-resolution targets), falls back to content positions strictly after the
    first token and before the final query token.
    """
    n_layer = model.config.n_layer
    n_head = model.config.n_head
    entity_scores = np.zeros((n_layer, n_head), dtype=np.float64)
    sink_scores = np.zeros((n_layer, n_head), dtype=np.float64)
    entity_count = 0

    rel_idx = [i for i, p in enumerate(clean_pairs) if p["category"] in ("entity_tracking", "pronoun_resolution")]
    # For each query sample we need its actual last valid position; padded positions
    # are ignored since attention is causal and we only read valid query rows.
    for layer in range(n_layer):
        pat = clean_cache[f"attn_pattern.{layer}"]  # (B, H, T, T)
        for i in rel_idx:
            ids = clean_token_ids[i]
            L = len(ids)
            if L < 2:
                continue
            tgt = clean_pairs[i]["target_id"]
            positions = [j for j in range(L - 1) if ids[j] == tgt]
            if not positions:
                positions = list(range(1, max(1, L - 1)))
            if not positions:
                continue
            # pat[i, :, L-1, positions].sum(-1) -> (H,)
            entity_scores[layer] += pat[i, :, L - 1, positions].sum(-1).cpu().numpy()
            entity_count += 1

        # Sink score: mean attention onto key position 0 from valid query positions t>=1
        for i in range(len(clean_pairs)):
            L = len(clean_token_ids[i])
            if L < 2:
                continue
            sink_scores[layer] += pat[i, :, 1:L, 0].mean(-1).cpu().numpy()
        sink_scores[layer] /= max(1, len(clean_pairs))

    if entity_count:
        entity_scores /= entity_count
    return (
        torch.tensor(entity_scores, dtype=torch.float32),
        torch.tensor(sink_scores, dtype=torch.float32),
    )


@torch.no_grad()
def eval_checkpoint(
    tok: Tokenizer,
    pairs: list[dict],
    clean_token_ids: list[list[int]],
    corrupted_token_ids: list[list[int]],
    clean_pad: torch.Tensor,
    clean_lengths: torch.Tensor,
    corr_pad: torch.Tensor,
    corr_lengths: torch.Tensor,
    weights_path: Path,
    meta: dict,
) -> dict:
    model_cfg = ModelConfig.from_dict(meta["model_config"])
    model = TinyLM(model_cfg)
    load_developmental_checkpoint(model, weights_path)
    model.eval()

    # Validation loss / perplexity (same 32 x 16 x 256 token budget as training)
    val_ds = MemmapDataset(Path("data/artifacts/val.bin"), seq_len=model_cfg.seq_len)
    val_loss, val_ppl = eval_val_loss(model, val_ds, micro_bs=16, num_batches=32)

    # Clean diagnostic forward with full cache (for logit lens + attention probes)
    clean_cache: dict[str, torch.Tensor] = {}
    clean_last, _, _ = run_batched_ids(model, clean_pad, clean_lengths, cache=clean_cache)
    clean_metrics = diagnostic_metrics(clean_last, pairs)

    # Corrupted diagnostic forward
    corr_last, _, _ = run_batched_ids(model, corr_pad, corr_lengths, cache=None)
    corrupted_metrics = diagnostic_metrics(corr_last, pairs)

    # Logit lens across layers 0..7 (batched equivalent of evaluation.diagnostics.logit_lens_diffs)
    B = len(pairs)
    pos_idx = clean_lengths - 1
    batch_idx = torch.arange(B)
    target_ids = torch.tensor([p["target_id"] for p in pairs], dtype=torch.long)
    distractor_ids = torch.tensor([p["distractor_id"] for p in pairs], dtype=torch.long)
    logit_lens: list[float] = []
    logit_lens_by_cat: dict[str, list[float]] = {c: [] for c in CATEGORIES}
    for layer in range(model_cfg.n_layer):
        h = clean_cache[f"resid_post.{layer}"][batch_idx, pos_idx, :]
        lens_logits = model.lm_head(model.ln_f(h))
        diffs = (
            lens_logits[batch_idx, target_ids] - lens_logits[batch_idx, distractor_ids]
        ).double()
        logit_lens.append(float(diffs.mean().item()))
        for cat in CATEGORIES:
            idx = torch.tensor([i for i, p in enumerate(pairs) if p["category"] == cat], dtype=torch.long)
            logit_lens_by_cat[cat].append(float(diffs[idx].mean().item()))

    # Previous-token and induction scores
    x_val, _ = val_ds.get_batch_by_index(0, 8)
    from interpretability.circuit_probes import compute_prev_token_scores, compute_induction_scores

    prev_scores = compute_prev_token_scores(model, x_val)
    induction_scores = compute_induction_scores(
        model, batch_size=16, half_len=40, seed=42
    )

    # Entity/pronoun & sink attention probes from clean diagnostic patterns
    entity_scores, sink_scores = compute_entity_pronoun_and_sink_scores(
        model, pairs, clean_token_ids, clean_cache
    )

    # Per-pair logit diffs (clean and corrupted) for later analysis
    clean_diffs = (
        clean_last[batch_idx, target_ids] - clean_last[batch_idx, distractor_ids]
    ).double()
    corr_diffs = (
        corr_last[batch_idx, target_ids] - corr_last[batch_idx, distractor_ids]
    ).double()

    def top_heads_from(mat: torch.Tensor, k: int = 3) -> list[dict]:
        flat = mat.flatten()
        vals, idxs = torch.topk(flat, k=min(k, flat.numel()))
        out = []
        for v, idx in zip(vals.tolist(), idxs.tolist()):
            l, h = divmod(idx, model_cfg.n_head)
            out.append({"layer": l, "head": h, "score": float(v)})
        return out

    record = {
        "checkpoint": weights_path.name,
        "tokens_seen": int(meta["tokens_seen"]),
        "step": int(meta["step"]),
        "milestone_target": meta.get("milestone_target"),
        "val_loss": val_loss,
        "val_perplexity": val_ppl,
        "diagnostics": {
            "clean": clean_metrics,
            "corrupted": corrupted_metrics,
        },
        "prev_token_scores": arr(prev_scores),
        "prev_token_top_heads": top_heads_from(prev_scores),
        "induction_scores": arr(induction_scores),
        "induction_top_heads": top_heads_from(induction_scores),
        "entity_pronoun_attention_scores": arr(entity_scores),
        "entity_pronoun_top_heads": top_heads_from(entity_scores),
        "sink_scores": arr(sink_scores),
        "sink_top_heads": top_heads_from(sink_scores),
        "logit_lens_diffs": logit_lens,
        "logit_lens_diffs_by_category": logit_lens_by_cat,
        "clean_pair_logit_diffs": arr(clean_diffs),
        "corrupted_pair_logit_diffs": arr(corr_diffs),
    }
    del model, clean_cache, clean_last, corr_last
    gc.collect()
    return record


@torch.no_grad()
def generate_fixed_prompts(
    tok: Tokenizer,
    model: TinyLM,
    max_new_tokens: int = 80,
) -> list[dict]:
    model.eval()
    results = []
    for prompt in FIXED_PROMPTS:
        prompt_ids = tokenize_no_special(tok, prompt)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long)
        greedy = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=None,
            stop_on_eos=True,
        )
        torch.manual_seed(42)
        sampled = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_k=40,
            stop_on_eos=True,
        )
        gen_greedy_ids = greedy[0, len(prompt_ids):].tolist()
        gen_sampled_ids = sampled[0, len(prompt_ids):].tolist()
        results.append(
            {
                "prompt": prompt,
                "greedy_ids": gen_greedy_ids,
                "greedy_text": clean_text(tok, gen_greedy_ids),
                "sampled_temperature_0.8_ids": gen_sampled_ids,
                "sampled_temperature_0.8_text": clean_text(tok, gen_sampled_ids),
            }
        )
    return results


@torch.no_grad()
def experiment_a_neuron_atlas(
    model: TinyLM,
    tok: Tokenizer,
    val_data: np.memmap,
    seq_len: int = 256,
    batch_size: int = 16,
    top_k: int = 3,
    context_radius: int = 16,
    max_sequences: int | None = None,
) -> tuple[dict, dict]:
    """Scan val.bin and collect top-activating contexts + activation statistics per neuron."""
    model.eval()
    n_layer = model.config.n_layer
    n_neurons = model.config.d_ff
    n_tokens_total = len(val_data)
    n_sequences = (n_tokens_total - 1) // seq_len
    if max_sequences is not None:
        n_sequences = min(n_sequences, max_sequences)

    top_vals = torch.full((n_layer, top_k, n_neurons), float("-inf"), dtype=torch.float32)
    top_pos = torch.zeros((n_layer, top_k, n_neurons), dtype=torch.long)
    active_counts = torch.zeros((n_layer, n_neurons), dtype=torch.int64)
    act_sums = torch.zeros((n_layer, n_neurons), dtype=torch.float64)
    tokens_processed = 0

    processed = 0
    while processed < n_sequences:
        bs = min(batch_size, n_sequences - processed)
        seq_indices = np.arange(processed, processed + bs)
        offsets = seq_indices * seq_len
        # Build (bs, seq_len) inputs directly from val memmap
        x_np = np.stack([val_data[o : o + seq_len] for o in offsets]).astype(np.int64)
        x = torch.from_numpy(x_np)

        def make_hook(layer: int):
            def hook_fn(h: torch.Tensor) -> torch.Tensor:
                # h: (B, T, n_neurons)
                B, T, D = h.shape
                acts = h.detach().reshape(B * T, D)
                vals, local_idx = torch.topk(acts, k=min(top_k, B * T), dim=0)
                # local_idx: (top_k, D) row in [0, B*T)
                sample_i = torch.div(local_idx, T, rounding_mode="floor")
                pos_i = local_idx % T
                global_idx = (processed + sample_i) * seq_len + pos_i
                cat_vals = torch.cat([top_vals[layer], vals], dim=0)
                cat_pos = torch.cat([top_pos[layer], global_idx], dim=0)
                new_vals, order = torch.topk(cat_vals, k=top_k, dim=0)
                top_vals[layer] = new_vals
                top_pos[layer] = torch.gather(cat_pos, 0, order)
                active_counts[layer] += (acts > 1e-3).sum(dim=0).to(torch.int64)
                act_sums[layer] += acts.sum(dim=0).to(torch.float64)
                return h

            return hook_fn

        hooks = {f"mlp_post.{l}": make_hook(l) for l in range(n_layer)}
        model(x, doc_masking=True, hooks=hooks)
        tokens_processed += bs * seq_len
        processed += bs
        if processed % (batch_size * 20) == 0 or processed == n_sequences:
            print(
                f"  [neuron atlas] scanned {processed}/{n_sequences} seqs "
                f"({tokens_processed:,} tokens)",
                flush=True,
            )

    # Assemble atlas
    atlas: dict = {
        "tokens_scanned": int(tokens_processed),
        "sequences_scanned": int(n_sequences),
        "top_k": top_k,
        "layers": [],
    }
    summary_layers = []
    dead_total = 0

    for layer in range(n_layer):
        neurons_out = []
        max_acts = top_vals[layer, 0, :].clone()
        max_acts = torch.where(torch.isfinite(max_acts), max_acts, torch.zeros_like(max_acts))
        dead_mask = max_acts <= 1e-4
        dead_count = int(dead_mask.sum().item())
        dead_total += dead_count
        mean_act = (act_sums[layer] / max(1, tokens_processed)).float()
        active_freq = active_counts[layer].float() / max(1, tokens_processed)

        # Sort neurons descending by max activation for a per-layer ranking
        order = torch.argsort(max_acts, descending=True)
        top_neurons_summary = [
            {
                "neuron": int(n_idx),
                "max_activation": float(max_acts[n_idx].item()),
                "mean_activation": float(mean_act[n_idx].item()),
                "active_frequency": float(active_freq[n_idx].item()),
            }
            for n_idx in order[:10].tolist()
        ]
        summary_layers.append(
            {
                "layer": layer,
                "dead_neurons": dead_count,
                "dead_fraction": dead_count / n_neurons,
                "near_dead_fraction": float((active_freq < 1e-5).float().mean().item()),
                "mean_activation": float(mean_act.mean().item()),
                "mean_max_activation": float(max_acts.mean().item()),
                "top_neurons": top_neurons_summary,
            }
        )

        for n_idx in range(n_neurons):
            contexts = []
            for rank in range(top_k):
                val = float(top_vals[layer, rank, n_idx].item())
                if not math.isfinite(val) or val <= 0.0:
                    continue
                pos = int(top_pos[layer, rank, n_idx].item())
                start = max(0, pos - context_radius)
                end = min(n_tokens_total, pos + context_radius + 1)
                ctx_ids = val_data[start:end].tolist()
                contexts.append(
                    {
                        "activation": val,
                        "token_index": pos,
                        "context": clean_text(tok, ctx_ids),
                        "context_token_ids": [int(t) for t in ctx_ids],
                        "center_offset": pos - start,
                    }
                )
            neurons_out.append(
                {
                    "neuron": int(n_idx),
                    "max_activation": float(max_acts[n_idx].item()),
                    "mean_activation": float(mean_act[n_idx].item()),
                    "active_frequency": float(active_freq[n_idx].item()),
                    "dead": bool(dead_mask[n_idx].item()),
                    "top_contexts": contexts,
                }
            )
        atlas["layers"].append({"layer": layer, "neurons": neurons_out})

    summary = {
        "tokens_scanned": int(tokens_processed),
        "sequences_scanned": int(n_sequences),
        "n_layers": n_layer,
        "n_neurons_per_layer": n_neurons,
        "total_neurons": n_layer * n_neurons,
        "dead_neurons_total": dead_total,
        "dead_fraction_overall": dead_total / (n_layer * n_neurons),
        "dead_threshold": 1e-4,
        "active_threshold": 1e-3,
        "layers": summary_layers,
    }
    return atlas, summary


def make_hooks_patch(key: str, clean_tensor: torch.Tensor):
    def hook_fn(x: torch.Tensor) -> torch.Tensor:
        return clean_tensor

    return hook_fn


@torch.no_grad()
def experiment_c_patching_and_ablations(
    model: TinyLM,
    pairs: list[dict],
    clean_pad: torch.Tensor,
    clean_lengths: torch.Tensor,
    corr_pad: torch.Tensor,
    corr_lengths: torch.Tensor,
) -> tuple[dict, dict]:
    """Batched head-level activation patching + MLP-layer patching + top-head ablations."""
    model.eval()
    n_layer = model.config.n_layer
    n_head = model.config.n_head
    B = len(pairs)
    batch_idx = torch.arange(B)
    target_ids = torch.tensor([p["target_id"] for p in pairs], dtype=torch.long)
    distractor_ids = torch.tensor([p["distractor_id"] for p in pairs], dtype=torch.long)

    # Clean cache and logits
    clean_cache: dict[str, torch.Tensor] = {}
    clean_last, _, _ = run_batched_ids(model, clean_pad, clean_lengths, cache=clean_cache)
    corr_last, _, _ = run_batched_ids(model, corr_pad, corr_lengths, cache=None)
    clean_diffs = (
        clean_last[batch_idx, target_ids] - clean_last[batch_idx, distractor_ids]
    ).double()
    corr_diffs = (
        corr_last[batch_idx, target_ids] - corr_last[batch_idx, distractor_ids]
    ).double()
    denom = clean_diffs - corr_diffs
    valid_denom = denom.abs() > 1e-6

    def logit_diffs_from_hooks(hooks: dict) -> torch.Tensor:
        logits, _ = model(corr_pad, hooks=hooks)
        last = gather_last_logits(logits, corr_lengths)
        del logits
        return (last[batch_idx, target_ids] - last[batch_idx, distractor_ids]).double()

    per_pair_restoration = torch.zeros((B, n_layer, n_head), dtype=torch.float32)
    patched_diffs = torch.zeros((n_layer, n_head), dtype=torch.float32)
    for layer in range(n_layer):
        for head in range(n_head):
            clean_z = clean_cache[f"attn_z.{layer}"]

            def hook_fn(z: torch.Tensor, head_idx: int = head, l_idx: int = layer) -> torch.Tensor:
                out = z.clone()
                out[:, :, head_idx, :] = clean_z[:, :, head_idx, :]
                return out

            diffs = logit_diffs_from_hooks({f"attn_z.{layer}": hook_fn})
            patched_diffs[layer, head] = float(diffs.mean().item())
            rest = torch.where(
                valid_denom,
                (diffs - corr_diffs) / torch.where(valid_denom, denom, torch.ones_like(denom)),
                torch.zeros_like(diffs),
            )
            per_pair_restoration[:, layer, head] = rest.float()
        print(f"  [patching] finished layer {layer}/{n_layer}", flush=True)

    restoration_mean = per_pair_restoration.mean(dim=0)
    restoration_by_category = {}
    patched_diff_by_category = {}
    for cat in CATEGORIES:
        idx = torch.tensor([i for i, p in enumerate(pairs) if p["category"] == cat], dtype=torch.long)
        restoration_by_category[cat] = arr(per_pair_restoration[idx].mean(dim=0))
        patched_diff_by_category[cat] = arr(patched_diffs)

    # MLP layer patching curve: patch mlp_post[l] from clean into corrupted run
    mlp_restoration = []
    for layer in range(n_layer):
        clean_mlp = clean_cache[f"mlp_post.{layer}"]
        diffs = logit_diffs_from_hooks({f"mlp_post.{layer}": make_hooks_patch(f"mlp_post.{layer}", clean_mlp)})
        rest = torch.where(
            valid_denom,
            (diffs - corr_diffs) / torch.where(valid_denom, denom, torch.ones_like(denom)),
            torch.zeros_like(diffs),
        )
        mlp_restoration.append(float(rest.mean().item()))

    patching = {
        "n_pairs": B,
        "clean_mean_logit_diff": float(clean_diffs.mean().item()),
        "corrupted_mean_logit_diff": float(corr_diffs.mean().item()),
        "patched_logit_diffs_mean": arr(patched_diffs),
        "restoration_scores_mean": arr(restoration_mean),
        "restoration_scores_by_category": restoration_by_category,
        "mlp_layer_restoration": mlp_restoration,
        "per_pair_restoration": arr(per_pair_restoration),
        "per_pair_clean_logit_diffs": arr(clean_diffs),
        "per_pair_corrupted_logit_diffs": arr(corr_diffs),
    }

    # Validate batched implementation against activation_patching_head_grid on equal-length pairs
    from interpretability.interventions import activation_patching_head_grid

    validation_samples = []
    for i, p in enumerate(pairs):
        if len(p["_clean_ids"]) == len(p["_corrupted_ids"]):
            validation_samples.append(i)
            if len(validation_samples) >= 3:
                break
    validation = []
    for i in validation_samples:
        cids = torch.tensor([pairs[i]["_clean_ids"]], dtype=torch.long)
        xids = torch.tensor([pairs[i]["_corrupted_ids"]], dtype=torch.long)
        direct = activation_patching_head_grid(
            model, cids, xids, pairs[i]["target_id"], pairs[i]["distractor_id"]
        )
        max_abs_diff = float(
            np.abs(
                np.array(direct["restoration_scores"])
                - per_pair_restoration[i].numpy()
            ).max()
        )
        validation.append(
            {
                "pair_id": pairs[i]["id"],
                "direct_vs_batched_max_abs_diff": max_abs_diff,
                "direct_clean_logit_diff": direct["clean_logit_diff"],
                "direct_corrupted_logit_diff": direct["corrupted_logit_diff"],
            }
        )
    patching["validation_vs_activation_patching_head_grid"] = validation

    # Top causal heads ablation (zero and mean)
    flat_rest = restoration_mean.flatten()
    top_vals, top_idx = torch.topk(flat_rest, k=min(8, flat_rest.numel()))
    top_heads = []
    for v, idx in zip(top_vals.tolist(), top_idx.tolist()):
        l, h = divmod(idx, n_head)
        top_heads.append((l, h, float(v)))

    clean_metrics = diagnostic_metrics(clean_last, pairs)

    # Mean z per head over real clean prompt tokens (for mean ablation)
    clean_z_list = [clean_cache[f"attn_z.{l}"] for l in range(n_layer)]
    mask = (torch.arange(clean_pad.size(1)).unsqueeze(0) < clean_lengths.unsqueeze(1)).unsqueeze(-1).unsqueeze(-1)
    mask_sum = mask.sum().clamp(min=1)

    def clean_metrics_from_hooks(hooks: dict) -> dict:
        logits, _ = model(clean_pad, hooks=hooks)
        last = gather_last_logits(logits, clean_lengths)
        del logits
        return diagnostic_metrics(last, pairs)

    ablation_results = []
    for (layer, head, rest_score) in top_heads:
        # Zero ablation
        def zero_hook(z: torch.Tensor, h_idx: int = head) -> torch.Tensor:
            out = z.clone()
            out[:, :, h_idx, :] = 0.0
            return out

        zero_metrics = clean_metrics_from_hooks({f"attn_z.{layer}": zero_hook})

        # Mean ablation (mean over valid positions and examples for that head)
        z_all = clean_z_list[layer]
        mean_z = (z_all.float() * mask).sum(dim=(0, 1)) / mask_sum  # (n_head, d_head)
        mean_vec = mean_z[head].detach()

        def mean_hook(z: torch.Tensor, h_idx: int = head, repl: torch.Tensor = mean_vec) -> torch.Tensor:
            out = z.clone()
            out[:, :, h_idx, :] = repl
            return out

        mean_metrics = clean_metrics_from_hooks({f"attn_z.{layer}": mean_hook})

        ablation_results.append(
            {
                "layer": layer,
                "head": head,
                "patching_restoration": rest_score,
                "baseline_accuracy": clean_metrics["accuracy"],
                "baseline_mean_logit_diff": clean_metrics["mean_logit_diff"],
                "zero_ablation": zero_metrics,
                "mean_ablation": mean_metrics,
                "zero_accuracy_drop": clean_metrics["accuracy"] - zero_metrics["accuracy"],
                "zero_logit_diff_delta": zero_metrics["mean_logit_diff"] - clean_metrics["mean_logit_diff"],
                "mean_accuracy_drop": clean_metrics["accuracy"] - mean_metrics["accuracy"],
                "mean_logit_diff_delta": mean_metrics["mean_logit_diff"] - clean_metrics["mean_logit_diff"],
            }
        )
        print(
            f"  [ablation] L{layer}H{head}: rest={rest_score:.3f} "
            f"zero_delta={zero_metrics['mean_logit_diff'] - clean_metrics['mean_logit_diff']:+.3f} "
            f"mean_delta={mean_metrics['mean_logit_diff'] - clean_metrics['mean_logit_diff']:+.3f}",
            flush=True,
        )

    ablations = {
        "top_causal_heads": [
            {"layer": l, "head": h, "patching_restoration": sc} for l, h, sc in top_heads
        ],
        "baseline_diagnostics": clean_metrics,
        "ablation_results": ablation_results,
    }
    return patching, ablations


def build_taxonomy(final_record: dict, patching: dict) -> dict:
    n_layer = 8
    n_head = 8
    prev = np.array(final_record["prev_token_scores"])
    ind = np.array(final_record["induction_scores"])
    ent = np.array(final_record["entity_pronoun_attention_scores"])
    sink = np.array(final_record["sink_scores"])
    rest = np.array(patching["restoration_scores_mean"])

    heads = []
    for l in range(n_layer):
        for h in range(n_head):
            heads.append(
                {
                    "layer": l,
                    "head": h,
                    "prev_token_score": float(prev[l, h]),
                    "induction_score": float(ind[l, h]),
                    "entity_pronoun_attention": float(ent[l, h]),
                    "sink_score": float(sink[l, h]),
                    "patching_restoration": float(rest[l, h]),
                }
            )

    def top_of(feature: str, k: int = 5) -> list[dict]:
        ranked = sorted(heads, key=lambda x: x[feature], reverse=True)[:k]
        return [
            {
                "layer": r["layer"],
                "head": r["head"],
                "name": f"L{r['layer']}H{r['head']}",
                "score": r[feature],
            }
            for r in ranked
        ]

    # Simple functional labels: assign each head to its strongest role if it stands out,
    # otherwise label as "other". Thresholds are intentionally interpretable and reported.
    for hd in heads:
        scores = {
            "induction": hd["induction_score"],
            "prev_token": hd["prev_token_score"],
            "entity_pronoun": hd["entity_pronoun_attention"],
            "sink": hd["sink_score"],
        }
        label = "other"
        if hd["induction_score"] >= 0.12:
            label = "induction"
        elif hd["sink_score"] >= 0.35:
            label = "sink"
        elif hd["entity_pronoun_attention"] >= 0.30:
            label = "entity_pronoun"
        elif hd["prev_token_score"] >= 0.35:
            label = "prev_token"
        hd["label"] = label
        hd["strongest_feature"] = max(scores, key=scores.get)

    label_counts = defaultdict(int)
    for hd in heads:
        label_counts[hd["label"]] += 1

    return {
        "n_heads": len(heads),
        "thresholds": {
            "induction": 0.12,
            "sink": 0.35,
            "entity_pronoun": 0.30,
            "prev_token": 0.35,
        },
        "label_counts": dict(label_counts),
        "top_heads": {
            "induction": top_of("induction_score"),
            "prev_token": top_of("prev_token_score"),
            "entity_pronoun": top_of("entity_pronoun_attention"),
            "sink": top_of("sink_score"),
            "patching_restoration": top_of("patching_restoration"),
        },
        "heads": heads,
    }


def plot_all(
    results_dir: Path,
    records: list[dict],
    patching: dict,
    taxonomy: dict,
    neuron_summary: dict,
    generations: dict,
) -> list[str]:
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    tokens_m = [r["tokens_seen"] / 1e6 for r in records]

    # 1. Loss curves from metrics.jsonl + developmental val losses
    metrics_path = results_dir / "metrics.jsonl"
    train_steps, train_tokens, train_loss = [], [], []
    val_steps, val_tokens, val_loss = [], [], []
    if metrics_path.exists():
        for line in metrics_path.read_text().splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event") == "train":
                train_steps.append(ev["step"])
                train_tokens.append(ev["tokens"] / 1e6)
                train_loss.append(ev["loss"])
            elif ev.get("event") == "val":
                val_steps.append(ev["step"])
                val_tokens.append(ev["tokens"] / 1e6)
                val_loss.append(ev["val_loss"])

    fig, ax = plt.subplots(figsize=(9, 5))
    if train_tokens:
        ax.plot(train_tokens, train_loss, label="train loss (logged)", alpha=0.5, linewidth=1)
    if val_tokens:
        ax.plot(val_tokens, val_loss, label="val loss (val_interval)", marker="o", markersize=3, linewidth=1.5)
    ax.plot(tokens_m, [r["val_loss"] for r in records], label="val loss @ milestones", marker="s", markersize=5)
    ax.set_xlabel("Tokens seen (millions)")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Maritime TinyLM v1 — Training & Validation Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = fig_dir / "loss_curve.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p.relative_to(results_dir)))

    # 2. Diagnostic emergence
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(CATEGORIES)))
    for c, cat in zip(colors, CATEGORIES):
        acc = [r["diagnostics"]["clean"]["by_category"][cat]["accuracy"] for r in records]
        ld = [r["diagnostics"]["clean"]["by_category"][cat]["mean_logit_diff"] for r in records]
        axes[0].plot(tokens_m, acc, marker="o", markersize=4, label=cat, color=c)
        axes[1].plot(tokens_m, ld, marker="o", markersize=4, label=cat, color=c)
    overall_acc = [r["diagnostics"]["clean"]["accuracy"] for r in records]
    overall_ld = [r["diagnostics"]["clean"]["mean_logit_diff"] for r in records]
    axes[0].plot(tokens_m, overall_acc, color="black", linestyle="--", linewidth=2, label="overall")
    axes[1].plot(tokens_m, overall_ld, color="black", linestyle="--", linewidth=2, label="overall")
    axes[0].set_title("Narrative diagnostic accuracy (clean)")
    axes[0].set_ylabel("Accuracy")
    axes[1].set_title("Mean logit(target) - logit(distractor)")
    axes[1].set_ylabel("Logit difference")
    for ax in axes:
        ax.set_xlabel("Tokens seen (millions)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    p = fig_dir / "diagnostic_emergence.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p.relative_to(results_dir)))

    # 3. Induction / prev-token / entity head heatmaps (final checkpoint)
    final = records[-1]
    matrices = [
        ("Previous-token score", np.array(final["prev_token_scores"]), "viridis"),
        ("Induction score", np.array(final["induction_scores"]), "viridis"),
        ("Entity/pronoun attention", np.array(final["entity_pronoun_attention_scores"]), "viridis"),
        ("Attention sink score", np.array(final["sink_scores"]), "viridis"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, (title, mat, cmap) in zip(axes, matrices):
        im = ax.imshow(mat, aspect="auto", cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
        ax.set_xticks(range(mat.shape[1]))
        ax.set_yticks(range(mat.shape[0]))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Attention head features @ 100M checkpoint ({final['checkpoint']})")
    fig.tight_layout()
    p = fig_dir / "attention_taxonomy.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p.relative_to(results_dir)))

    # 4. Induction / prev-token trajectories + emergence alongside loss & accuracy
    top_ind = taxonomy["top_heads"]["induction"][:3]
    top_prev = taxonomy["top_heads"]["prev_token"][:3]
    top_ent = taxonomy["top_heads"]["entity_pronoun"][:3]

    def traj(mat_key: str, layer: int, head: int) -> list[float]:
        return [r[mat_key][layer][head] for r in records]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    ax = axes[0, 0]
    ax.plot(tokens_m, [r["val_loss"] for r in records], marker="o", color="black")
    ax.set_title("Validation loss")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for cat in CATEGORIES:
        ax.plot(
            tokens_m,
            [r["diagnostics"]["clean"]["by_category"][cat]["accuracy"] for r in records],
            marker="o",
            markersize=4,
            label=cat,
        )
    ax.plot(tokens_m, [r["diagnostics"]["clean"]["accuracy"] for r in records], color="black", linestyle="--", label="overall")
    ax.set_title("Diagnostic accuracy (clean)")
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for hd in top_ind:
        ax.plot(
            tokens_m,
            traj("induction_scores", hd["layer"], hd["head"]),
            marker="o",
            markersize=4,
            label=f"induction L{hd['layer']}H{hd['head']}",
        )
    for hd in top_prev:
        ax.plot(
            tokens_m,
            traj("prev_token_scores", hd["layer"], hd["head"]),
            marker="s",
            markersize=4,
            linestyle="--",
            label=f"prev L{hd['layer']}H{hd['head']}",
        )
    ax.set_title("Top induction & previous-token head trajectories")
    ax.set_ylabel("Mean attention score")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1, 1]
    for hd in top_ent:
        ax.plot(
            tokens_m,
            traj("entity_pronoun_attention_scores", hd["layer"], hd["head"]),
            marker="o",
            markersize=4,
            label=f"entity/pronoun L{hd['layer']}H{hd['head']}",
        )
    ax.set_title("Top entity/pronoun attention trajectories")
    ax.set_ylabel("Mean attention score")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    for ax in axes.ravel():
        ax.set_xlabel("Tokens seen (millions)")
    fig.suptitle("Circuit emergence trajectories across developmental checkpoints")
    fig.tight_layout()
    p = fig_dir / "circuit_emergence.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p.relative_to(results_dir)))

    # Separate induction/prev-token trajectories figure to mirror deliverable list
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for hd in top_ind:
        axes[0].plot(
            tokens_m,
            traj("induction_scores", hd["layer"], hd["head"]),
            marker="o",
            markersize=4,
            label=f"L{hd['layer']}H{hd['head']}",
        )
    axes[0].set_title("Induction head scores (top 3 @ 100M)")
    axes[0].set_ylabel("Induction score")
    axes[0].legend(fontsize=8)
    for hd in top_prev:
        axes[1].plot(
            tokens_m,
            traj("prev_token_scores", hd["layer"], hd["head"]),
            marker="s",
            markersize=4,
            label=f"L{hd['layer']}H{hd['head']}",
        )
    axes[1].set_title("Previous-token head scores (top 3 @ 100M)")
    axes[1].set_ylabel("Previous-token attention")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Tokens seen (millions)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    p = fig_dir / "induction_prev_token_trajectories.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p.relative_to(results_dir)))

    # 5. 8x8 activation-patching heatmaps
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    panels = [("All 200 pairs", np.array(patching["restoration_scores_mean"]))]
    for cat in CATEGORIES:
        panels.append((cat, np.array(patching["restoration_scores_by_category"][cat])))
    panels = panels[:5]
    all_vals = np.concatenate([p[1].ravel() for p in panels])
    vmax = max(abs(all_vals).max(), 1e-6)
    for ax, (title, mat) in zip(axes.ravel(), panels):
        im = ax.imshow(mat, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(f"Head patching restoration — {title}", fontsize=10)
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
        ax.set_xticks(range(mat.shape[1]))
        ax.set_yticks(range(mat.shape[0]))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # Last panel: MLP layer restoration curve
    ax = axes.ravel()[5]
    layers = list(range(len(patching["mlp_layer_restoration"])))
    ax.plot(layers, patching["mlp_layer_restoration"], marker="o", color="purple")
    ax.set_title("MLP layer patching restoration")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean restoration score")
    ax.set_xticks(layers)
    ax.grid(alpha=0.3)
    fig.suptitle("Causal interventions: clean→corrupted activation patching @ 100M checkpoint")
    fig.tight_layout()
    p = fig_dir / "patching_heatmaps.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p.relative_to(results_dir)))

    # 6. Neuron atlas summary
    layers_n = [l["layer"] for l in neuron_summary["layers"]]
    dead_frac = [l["dead_fraction"] for l in neuron_summary["layers"]]
    mean_max = [l["mean_max_activation"] for l in neuron_summary["layers"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(layers_n, dead_frac, color="salmon")
    axes[0].set_title(f"Dead MLP neurons by layer (overall {neuron_summary['dead_fraction_overall']*100:.1f}%)")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Dead fraction")
    axes[0].set_xticks(layers_n)
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].plot(layers_n, mean_max, marker="o", color="teal")
    axes[1].set_title("Mean max MLP activation by layer")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Mean max post-GELU activation")
    axes[1].set_xticks(layers_n)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p = fig_dir / "neuron_atlas.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p.relative_to(results_dir)))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Maritime TinyLM Phase 3 interpretability suite")
    parser.add_argument("--root", default=".")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--neuron-atlas-max-sequences", type=int, default=None)
    parser.add_argument("--skip-neuron-atlas", action="store_true")
    parser.add_argument("--skip-patching", action="store_true")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    root = Path(args.root).resolve()
    os.chdir(root)
    t_start = time.time()
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "generations").mkdir(parents=True, exist_ok=True)
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file("data/artifacts/tokenizer.json")
    pairs = json.loads(Path("evaluation/diagnostics_data.json").read_text())
    for p in pairs:
        p["_clean_ids"] = tokenize_no_special(tok, p["clean_prompt"])
        p["_corrupted_ids"] = tokenize_no_special(tok, p["corrupted_prompt"])
        assert len(p["_clean_ids"]) <= 256 and len(p["_corrupted_ids"]) <= 256

    clean_token_ids = [p["_clean_ids"] for p in pairs]
    corrupted_token_ids = [p["_corrupted_ids"] for p in pairs]
    shared_max_len = max(len(x) for x in clean_token_ids + corrupted_token_ids)
    clean_pad, clean_lengths = pad_batch(clean_token_ids, pad_id=0, max_len=shared_max_len)
    corr_pad, corr_lengths = pad_batch(corrupted_token_ids, pad_id=0, max_len=shared_max_len)

    dev_dir = Path("checkpoints/developmental")
    ckpt_files = sorted(dev_dir.glob("tokens_*.safetensors"))
    print(f"Found {len(ckpt_files)} developmental checkpoints", flush=True)
    if len(ckpt_files) != 16:
        raise RuntimeError(
            f"Expected 16 developmental checkpoints, found {len(ckpt_files)}: "
            f"{[c.name for c in ckpt_files]}"
        )

    records = []
    gen_by_tokens = {}
    eval_path = results_dir / "developmental_eval.jsonl"
    eval_path.write_text("")
    for ci, weights_path in enumerate(ckpt_files):
        meta_path = weights_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text())
        t0 = time.time()
        print(
            f"[{ci+1}/{len(ckpt_files)}] Evaluating {weights_path.name} "
            f"(tokens={meta['tokens_seen']:,}, step={meta['step']}) ...",
            flush=True,
        )
        rec = eval_checkpoint(
            tok, pairs, clean_token_ids, corrupted_token_ids,
            clean_pad, clean_lengths, corr_pad, corr_lengths,
            weights_path, meta,
        )
        records.append(rec)
        with eval_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        # Generations at selected milestones
        if int(meta["tokens_seen"]) in GEN_MILESTONES:
            model_cfg = ModelConfig.from_dict(meta["model_config"])
            model = TinyLM(model_cfg)
            load_developmental_checkpoint(model, weights_path)
            model.eval()
            gens = generate_fixed_prompts(tok, model)
            gen_by_tokens[int(meta["tokens_seen"])] = {
                "checkpoint": weights_path.name,
                "tokens_seen": int(meta["tokens_seen"]),
                "step": int(meta["step"]),
                "generations": gens,
            }
            del model
            gc.collect()

        print(
            f"    val_loss={rec['val_loss']:.4f} val_ppl={rec['val_perplexity']:.2f} "
            f"clean_acc={rec['diagnostics']['clean']['accuracy']:.3f} "
            f"clean_ld={rec['diagnostics']['clean']['mean_logit_diff']:.3f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
        gc.collect()

    # Save generations
    gens_json = {
        "fixed_prompts": FIXED_PROMPTS,
        "selected_milestones": GEN_MILESTONES,
        "by_tokens_seen": {str(k): v for k, v in sorted(gen_by_tokens.items())},
    }
    jdump(gens_json, results_dir / "generations" / "fixed_prompt_generations.json")
    txt_lines = []
    for tokens_seen, entry in sorted(gen_by_tokens.items()):
        txt_lines.append(f"=== {tokens_seen/1e6:.1f}M tokens ({entry['checkpoint']}, step {entry['step']}) ===")
        for g in entry["generations"]:
            txt_lines.append(f"PROMPT: {g['prompt']}")
            txt_lines.append(f"  GREEDY: {g['greedy_text']}")
            txt_lines.append(f"  SAMPLE(T=0.8): {g['sampled_temperature_0.8_text']}")
        txt_lines.append("")
    (results_dir / "generations" / "fixed_prompts.txt").write_text("\n".join(txt_lines))

    # Final 100M checkpoint deep analyses
    final_weights = ckpt_files[-1]
    final_meta = json.loads(final_weights.with_suffix(".json").read_text())
    model_cfg = ModelConfig.from_dict(final_meta["model_config"])
    model = TinyLM(model_cfg)
    load_developmental_checkpoint(model, final_weights)
    model.eval()
    print(f"\nLoaded final checkpoint {final_weights.name} for deep analyses", flush=True)

    # Experiment A — Neuron Atlas
    if args.skip_neuron_atlas:
        neuron_atlas, neuron_summary = {"skipped": True}, {"skipped": True}
    else:
        print("\n=== Experiment A: MLP Neuron Atlas ===", flush=True)
        t0 = time.time()
        val_data = np.memmap("data/artifacts/val.bin", dtype=np.uint16, mode="r")
        neuron_atlas, neuron_summary = experiment_a_neuron_atlas(
            model, tok, val_data,
            seq_len=model_cfg.seq_len,
            batch_size=16,
            top_k=3,
            context_radius=16,
            max_sequences=args.neuron_atlas_max_sequences,
        )
        jdump(neuron_atlas, results_dir / "neuron_atlas.json")
        jdump(neuron_summary, results_dir / "neuron_atlas_summary.json")
        print(
            f"Neuron atlas done in {time.time()-t0:.1f}s: "
            f"dead={neuron_summary['dead_neurons_total']}/{neuron_summary['total_neurons']} "
            f"({neuron_summary['dead_fraction_overall']*100:.2f}%)",
            flush=True,
        )

    # Experiment C — Causal interventions (patching + ablations)
    if args.skip_patching:
        patching = {"skipped": True}
        ablations = {"skipped": True}
    else:
        print("\n=== Experiment C: Activation Patching & Ablations ===", flush=True)
        t0 = time.time()
        patching, ablations = experiment_c_patching_and_ablations(
            model, pairs, clean_pad, clean_lengths, corr_pad, corr_lengths
        )
        jdump(patching, results_dir / "activation_patching.json")
        jdump(ablations, results_dir / "ablations.json")
        print(f"Causal interventions done in {time.time()-t0:.1f}s", flush=True)

    # Experiment B — Attention Taxonomy
    print("\n=== Experiment B: Attention Taxonomy ===", flush=True)
    taxonomy = build_taxonomy(records[-1], patching)
    jdump(taxonomy, results_dir / "attention_taxonomy.json")

    # Plots
    print("\n=== Rendering figures ===", flush=True)
    saved = plot_all(results_dir, records, patching, taxonomy, neuron_summary, gens_json)

    manifest = {
        "phase": "phase3_interpretability",
        "script": "interpretability/run_phase3.py",
        "started_unix": t_start,
        "finished_unix": time.time(),
        "runtime_seconds": time.time() - t_start,
        "threads": args.threads,
        "checkpoints_evaluated": [r["checkpoint"] for r in records],
        "milestones_tokens": [r["tokens_seen"] for r in records],
        "figures": saved,
        "deliverables": [
            "results/developmental_eval.jsonl",
            "results/generations/fixed_prompt_generations.json",
            "results/generations/fixed_prompts.txt",
            "results/neuron_atlas.json",
            "results/neuron_atlas_summary.json",
            "results/activation_patching.json",
            "results/ablations.json",
            "results/attention_taxonomy.json",
            "results/figures/*.png",
        ],
        "neuron_atlas_skipped": args.skip_neuron_atlas,
        "neuron_atlas_max_sequences": args.neuron_atlas_max_sequences,
        "patching_skipped": args.skip_patching,
    }
    jdump(manifest, results_dir / "phase3_manifest.json")
    print(f"\nPhase 3 complete in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
