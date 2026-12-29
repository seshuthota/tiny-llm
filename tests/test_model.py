import torch

from evaluation.diagnostics import logit_lens_diffs
from interpretability.circuit_probes import (
    compute_induction_scores,
    compute_prev_token_scores,
)
from interpretability.interventions import (
    ablate_attention_head,
    activation_patching_head_grid,
    run_with_cache,
)
from model.config import ModelConfig
from model.transformer import TinyLM, build_doc_causal_mask


def test_parameter_count_and_weight_tying() -> None:
    cfg = ModelConfig()
    model = TinyLM(cfg)
    total = model.num_parameters()
    non_emb = model.num_parameters(non_embedding=True)
    # 8 layers, d=256, d_ff=1024, vocab=10k, seq_len=256, tied embeddings -> ~8.94M
    assert 8_800_000 < total < 9_100_000, f"Unexpected param count: {total}"
    assert 6_200_000 < non_emb < 6_500_000, f"Unexpected non-emb count: {non_emb}"
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_doc_causal_mask_blocks_cross_story_attention() -> None:
    # Story 0: [5, 6, 0(EOS)], Story 1: [7, 8]
    ids = torch.tensor([[5, 6, 0, 7, 8]], dtype=torch.long)
    mask = build_doc_causal_mask(ids, eos_token_id=0)[0, 0]  # (5, 5)
    # Token 3 (val=7, start of Story 1) must NOT attend to tokens 0, 1, 2
    assert mask[3, 0].item() is False
    assert mask[3, 1].item() is False
    assert mask[3, 2].item() is False
    assert mask[3, 3].item() is True
    assert mask[3, 4].item() is False
    # Token 4 (val=8) attends to tokens 3 and 4 only
    assert mask[4, :3].any().item() is False
    assert mask[4, 3].item() is True
    assert mask[4, 4].item() is True

    # End-to-end invariance: changing Story 0 tokens must not change Story 1 logits
    cfg = ModelConfig(n_layer=2, d_model=64, n_head=4, d_ff=128, vocab_size=100, seq_len=16)
    model = TinyLM(cfg).eval()
    ids_alt = torch.tensor([[99, 88, 0, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        logits_a, _ = model(ids, doc_masking=True)
        logits_b, _ = model(ids_alt, doc_masking=True)
    assert torch.allclose(logits_a[:, 3:], logits_b[:, 3:], atol=1e-5)


def test_fast_sdpa_matches_explicit_cache_path() -> None:
    cfg = ModelConfig(n_layer=2, d_model=64, n_head=4, d_ff=128, vocab_size=100, seq_len=16)
    model = TinyLM(cfg).eval()
    ids = torch.tensor([[4, 5, 0, 6, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        logits_fast, _ = model(ids, doc_masking=True)
        logits_cached, cache = run_with_cache(model, ids, doc_masking=True)
    assert torch.allclose(logits_fast, logits_cached, atol=1e-5)
    assert "attn_pattern.0" in cache
    assert "attn_z.1" in cache
    assert "mlp_post.1" in cache
    assert "resid_final" in cache


def test_circuit_probes_and_interventions() -> None:
    cfg = ModelConfig(n_layer=2, d_model=64, n_head=4, d_ff=128, vocab_size=100, seq_len=96)
    model = TinyLM(cfg).eval()
    clean = torch.randint(1, 100, (2, 12))
    corrupted = torch.randint(1, 100, (2, 12))

    prev_scores = compute_prev_token_scores(model, clean)
    ind_scores = compute_induction_scores(model, batch_size=4, half_len=16)
    assert prev_scores.shape == (2, 4)
    assert ind_scores.shape == (2, 4)

    patch_res = activation_patching_head_grid(model, clean, corrupted, target_token_id=5, distractor_token_id=6)
    assert patch_res["restoration_scores"].shape == (2, 4)

    ablated = ablate_attention_head(model, clean, layer=0, head=0)
    assert ablated.shape == (2, 12, 100)

    lens = logit_lens_diffs(model, clean, target_token_id=5, distractor_token_id=6)
    assert len(lens) == 2
