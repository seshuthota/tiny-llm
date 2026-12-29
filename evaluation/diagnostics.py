"""Diagnostic evaluation & logit-lens utilities."""

from __future__ import annotations

import torch

from model.transformer import TinyLM


@torch.no_grad()
def logit_lens_diffs(
    model: TinyLM,
    input_ids: torch.Tensor,
    target_token_id: int,
    distractor_token_id: int,
) -> list[float]:
    """Project resid_post[l] through ln_f + lm_head to track logit_diff across layers."""
    model.eval()
    cache: dict[str, torch.Tensor] = {}
    model(input_ids, cache=cache)

    diffs: list[float] = []
    for layer in range(model.config.n_layer):
        h = cache[f"resid_post.{layer}"][:, -1, :]  # (B, d_model)
        logits = model.lm_head(model.ln_f(h))
        diff = float((logits[:, target_token_id] - logits[:, distractor_token_id]).mean().item())
        diffs.append(diff)
    return diffs
