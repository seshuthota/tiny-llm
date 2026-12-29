from pathlib import Path

import torch

from model.config import ModelConfig
from model.transformer import TinyLM
from training.checkpoint import (
    load_developmental_checkpoint,
    load_resume_checkpoint,
    save_developmental_checkpoint,
    save_resume_checkpoint,
)
from training.optimizer import build_optimizer


def test_single_batch_overfit() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(n_layer=2, d_model=64, n_head=4, d_ff=128, vocab_size=64, seq_len=16)
    model = TinyLM(cfg)
    opt = build_optimizer(model, lr=5e-3, weight_decay=0.0)

    x = torch.randint(1, 64, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)

    _, init_loss = model(x, targets=y)
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()

    assert loss.item() < init_loss.item() * 0.2


def test_checkpoint_roundtrip_exact_parity(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(n_layer=2, d_model=64, n_head=4, d_ff=128, vocab_size=64, seq_len=16)
    model = TinyLM(cfg)
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.1)

    x = torch.randint(1, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))

    # Take 1 step so optimizer state is populated
    opt.zero_grad(set_to_none=True)
    _, loss = model(x, targets=y)
    loss.backward()
    opt.step()

    # Save developmental safetensors & verify exact load
    dev_path = save_developmental_checkpoint(model, tmp_path, tokens_seen=32, step=1)
    model_dev = TinyLM(cfg)
    load_developmental_checkpoint(model_dev, dev_path)
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model_dev(x)
    assert torch.allclose(l1, l2, atol=0.0)
    assert model_dev.lm_head.weight.data_ptr() == model_dev.tok_emb.weight.data_ptr()

    # Save resume checkpoint & verify exact next-step loss parity
    resume_path = save_resume_checkpoint(model, opt, tmp_path, step=1, tokens_seen=32, config={})

    # Reference next step
    opt.zero_grad(set_to_none=True)
    _, loss_ref = model(x, targets=y)
    loss_ref.backward()
    opt.step()
    with torch.no_grad():
        logits_ref, _ = model(x)

    # Resumed next step
    model_res = TinyLM(cfg)
    opt_res = build_optimizer(model_res, lr=1e-3, weight_decay=0.1)
    step, tokens = load_resume_checkpoint(model_res, opt_res, resume_path)
    assert step == 1 and tokens == 32

    opt_res.zero_grad(set_to_none=True)
    _, loss_res = model_res(x, targets=y)
    loss_res.backward()
    opt_res.step()
    with torch.no_grad():
        logits_res, _ = model_res(x)

    assert torch.allclose(logits_ref, logits_res, atol=1e-6)
