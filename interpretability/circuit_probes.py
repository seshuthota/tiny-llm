"""Automated developmental circuit probes: previous-token heads and induction heads."""

from __future__ import annotations

import torch

from model.transformer import TinyLM


@torch.no_grad()
def compute_prev_token_scores(
    model: TinyLM,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Return (n_layer, n_head) mean attention weight placed on position (t - 1)."""
    model.eval()
    cache: dict[str, torch.Tensor] = {}
    model(input_ids, cache=cache)

    n_layer = model.config.n_layer
    n_head = model.config.n_head
    scores = torch.zeros((n_layer, n_head), dtype=torch.float32)

    for layer in range(n_layer):
        # (B, H, T, T)
        pat = cache[f"attn_pattern.{layer}"]
        T = pat.size(-1)
        # Diagonal offset -1: query t attending to key t - 1
        diag = torch.diagonal(pat, offset=-1, dim1=-2, dim2=-1)  # (B, H, T-1)
        scores[layer] = diag.mean(dim=(0, 2)).cpu()
    return scores


@torch.no_grad()
def compute_induction_scores(
    model: TinyLM,
    batch_size: int = 16,
    half_len: int = 40,
    seed: int = 42,
) -> torch.Tensor:
    """Compute prefix-matching induction score on repeated random token sequences [BOS, A, A].

    For each position t in the second half (t = 1 + half_len + i), an induction head
    attends to position (1 + i + 1) — the token immediately following the prior occurrence
    of the current token. Returns (n_layer, n_head) tensor in [0, 1].
    """
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    vocab = model.config.vocab_size
    eos = model.config.eos_token_id

    # Sample random tokens in [1, vocab) to avoid EOS
    rand_seq = torch.randint(1, vocab, (batch_size, half_len), generator=gen)
    bos = torch.full((batch_size, 1), eos, dtype=torch.long)
    tokens = torch.cat([bos, rand_seq, rand_seq], dim=1)  # (B, 1 + 2*half_len)

    cache: dict[str, torch.Tensor] = {}
    model(tokens, cache=cache, doc_masking=False)

    n_layer = model.config.n_layer
    n_head = model.config.n_head
    scores = torch.zeros((n_layer, n_head), dtype=torch.float32)

    # Query positions in second half: q_pos = 1 + half_len + i for i in 0..half_len-2
    # Target key position (the token after the first occurrence): k_pos = 1 + i + 1 = i + 2
    q_idx = torch.arange(1 + half_len, 1 + 2 * half_len - 1)
    k_idx = torch.arange(2, 1 + half_len)

    for layer in range(n_layer):
        pat = cache[f"attn_pattern.{layer}"]  # (B, H, T, T)
        ind_attn = pat[:, :, q_idx, k_idx]  # (B, H, half_len - 1)
        scores[layer] = ind_attn.mean(dim=(0, 2)).cpu()
    return scores
