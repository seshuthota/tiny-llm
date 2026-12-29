"""Activation capture and causal intervention (activation patching & ablation) utilities."""

from __future__ import annotations

from typing import Callable, Optional

import torch

from model.transformer import TinyLM


@torch.no_grad()
def run_with_cache(
    model: TinyLM,
    input_ids: torch.Tensor,
    doc_masking: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.eval()
    cache: dict[str, torch.Tensor] = {}
    logits, _ = model(input_ids, doc_masking=doc_masking, cache=cache)
    return logits, cache


@torch.no_grad()
def patch_attention_head(
    model: TinyLM,
    corrupted_ids: torch.Tensor,
    clean_cache: dict[str, torch.Tensor],
    layer: int,
    head: int,
    position: Optional[int] = None,
) -> torch.Tensor:
    """Run corrupted_ids while patching attn_z[layer][:, :, head, :] from clean_cache."""
    model.eval()
    clean_z = clean_cache[f"attn_z.{layer}"]

    def hook_fn(z: torch.Tensor) -> torch.Tensor:
        out = z.clone()
        if position is None:
            out[:, :, head, :] = clean_z[:, :, head, :]
        else:
            out[:, position, head, :] = clean_z[:, position, head, :]
        return out

    logits, _ = model(corrupted_ids, hooks={f"attn_z.{layer}": hook_fn})
    return logits


@torch.no_grad()
def ablate_attention_head(
    model: TinyLM,
    input_ids: torch.Tensor,
    layer: int,
    head: int,
    replacement: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-ablate (or mean-ablate if replacement provided) a specific attention head."""
    model.eval()

    def hook_fn(z: torch.Tensor) -> torch.Tensor:
        out = z.clone()
        if replacement is None:
            out[:, :, head, :] = 0.0
        else:
            out[:, :, head, :] = replacement
        return out

    logits, _ = model(input_ids, hooks={f"attn_z.{layer}": hook_fn})
    return logits


@torch.no_grad()
def activation_patching_head_grid(
    model: TinyLM,
    clean_ids: torch.Tensor,
    corrupted_ids: torch.Tensor,
    target_token_id: int,
    distractor_token_id: int,
) -> dict[str, object]:
    """Compute (n_layer, n_head) causal restoration scores via head-level activation patching."""
    clean_logits, clean_cache = run_with_cache(model, clean_ids)
    corr_logits, _ = run_with_cache(model, corrupted_ids)

    clean_diff = float(
        (clean_logits[:, -1, target_token_id] - clean_logits[:, -1, distractor_token_id]).mean().item()
    )
    corr_diff = float(
        (corr_logits[:, -1, target_token_id] - corr_logits[:, -1, distractor_token_id]).mean().item()
    )
    denom = clean_diff - corr_diff

    n_layer = model.config.n_layer
    n_head = model.config.n_head
    patched_diffs = torch.zeros((n_layer, n_head), dtype=torch.float32)
    restoration = torch.zeros((n_layer, n_head), dtype=torch.float32)

    for layer in range(n_layer):
        for head in range(n_head):
            logits = patch_attention_head(model, corrupted_ids, clean_cache, layer, head)
            diff = float(
                (logits[:, -1, target_token_id] - logits[:, -1, distractor_token_id]).mean().item()
            )
            patched_diffs[layer, head] = diff
            if abs(denom) > 1e-6:
                restoration[layer, head] = (diff - corr_diff) / denom

    return {
        "clean_logit_diff": clean_diff,
        "corrupted_logit_diff": corr_diff,
        "patched_logit_diffs": patched_diffs,
        "restoration_scores": restoration,
    }
