"""Single-GPU trainer for the Track 2 24M model (EXTENSION_PLAN Exp A/B). GPU-first, unlike the CPU/DiLoCo code.

GPU optimisations: bf16 autocast, TF32 matmuls, fused AdamW, optional torch.compile, pinned host batches copied
with non_blocking, fused SDPA attention (the model's no-hook path, document-masked), no host syncs in the inner
loop except at log steps.

Schedule: warmup-stable-decay (WSD). Linear warmup for `--warmup-steps`, then constant LR. With `--decay-tokens`
> 0 the last part decays linearly to min_lr (for "final" branches). Constant LR means any two checkpoints of two
arms are comparable, and a run can be continued (Exp A) without an LR re-warm.

Data: contiguous uint16 train shards (data/prepare_multidomain.py) read in order; step s uses tokens
[s*TPU, (s+1)*TPU) of the concatenated stream (TPU = tokens per update = 16384), so resume is exact. The data
order is the same for every seed: seeds vary only the initialisation.

Checkpoints (eval_track2.py-compatible names): <run>/checkpoints/developmental/round_XXXX_tokens_XXXXXXXXXX.safetensors
(weights) every `--ckpt-every-tokens`, plus <run>/resume_latest.pt and any `--keep-resume-at` token counts
(model + optimizer + step) for exact continuation.

Usage:
  PYTHONPATH=. .venv-gpu/bin/python training/train_local_gpu.py --data-dir data/artifacts_local_py20 \
      --run-dir runs/local-24m-py20-s42 --seed 42 --total-tokens 360e6
  # continue the same run to 1B tokens:
  ... --resume runs/local-24m-py20-s42/resume_tokens_0360448000.pt --total-tokens 1e9
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file

import sys
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.config import ModelConfig  # noqa: E402
from model.transformer import TinyLM, build_doc_causal_mask  # noqa: E402
from training.optimizer import get_lr  # noqa: E402

VAL = {"cosmopedia": "val_cosmopedia.bin", "fineweb": "val_fineweb.bin", "python": "val_python.bin"}


class TokenStream:
    """Concatenated train shards as one int64 view, read by step index (exact resume)."""

    def __init__(self, data_dir: Path, seq_len: int, micro_bs: int):
        # meta.json is written only when data/prepare_multidomain.py has finished every shard
        meta = json.loads((data_dir / "meta.json").read_text())
        shards = [data_dir / s["path"] for s in meta["shards"]]
        self.arrs = [np.memmap(p, dtype=np.uint16, mode="r") for p in shards]
        self.lens = np.cumsum([0] + [len(a) for a in self.arrs])
        self.T, self.bs = seq_len, micro_bs
        self.pinned = torch.empty((micro_bs, seq_len + 1), dtype=torch.int64).pin_memory()

    @property
    def total(self) -> int:
        return int(self.lens[-1])

    def read(self, start: int, n: int) -> np.ndarray:
        out, pos = [], start
        while n > 0:
            i = int(np.searchsorted(self.lens, pos, side="right") - 1)
            off = pos - int(self.lens[i])
            take = min(n, len(self.arrs[i]) - off)
            out.append(np.asarray(self.arrs[i][off:off + take]))
            pos += take
            n -= take
        return np.concatenate(out)

    def micro_batch(self, start_token: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        # bs rows of T+1 tokens; consecutive rows overlap by one token so every token is a target once
        flat = self.read(start_token, self.bs * self.T + 1).astype(np.int64)
        rows = np.lib.stride_tricks.sliding_window_view(flat, self.T + 1)[:: self.T][: self.bs]
        self.pinned.copy_(torch.from_numpy(np.ascontiguousarray(rows)))
        b = self.pinned.to(device, non_blocking=True)
        return b[:, :-1], b[:, 1:]


def lr_at(step: int, total_steps: int, lr: float, min_lr: float, warmup: int, decay_steps: int) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    if decay_steps > 0 and step >= total_steps - decay_steps:
        frac = (step - (total_steps - decay_steps)) / max(1, decay_steps)
        return lr + (min_lr - lr) * frac
    return lr


@torch.no_grad()
def val_losses(model, data_dir: Path, seq_len: int, device, n_batches=16, bs=16) -> dict:
    model.eval()
    res = {}
    for dom, f in VAL.items():
        arr = np.memmap(data_dir / f, dtype=np.uint16, mode="r")
        n = min(n_batches * bs, (len(arr) - 1) // seq_len)
        x = torch.from_numpy(np.stack([np.asarray(arr[i * seq_len:(i + 1) * seq_len + 1], dtype=np.int64)
                                       for i in range(n)]))
        tot, cnt = 0.0, 0
        for i in range(0, n, bs):
            xb = x[i:i + bs].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(xb[:, :-1], doc_masking=True)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), xb[:, 1:].reshape(-1), reduction="sum")
            tot += float(loss)
            cnt += xb[:, 1:].numel()
        res[dom] = round(tot / cnt, 4)
    model.train()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "configs/tinylm_25m_diloco.yaml")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--val-dir", type=Path, default=None, help="default: --data-dir")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total-tokens", type=float, default=360e6)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--tokens-per-update", type=int, default=16384)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--decay-tokens", type=float, default=0.0)
    ap.add_argument("--cosine-total-tokens", type=float, default=0.0,
                    help="> 0: cosine decay to min_lr over this many tokens (Track 2 DiLoCo's schedule) instead of WSD")
    ap.add_argument("--ckpt-every-tokens", type=float, default=30e6)
    ap.add_argument("--keep-resume-at", type=float, nargs="*", default=[360e6])
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=None, help="benchmark: stop after N steps, no checkpoints")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    cfg_all = yaml.safe_load(args.config.read_text())
    cfg = ModelConfig.from_dict(cfg_all["model"])
    tc = cfg_all["training"]
    T = cfg.seq_len
    tpu = args.tokens_per_update
    accum = tpu // (args.micro_bs * T)
    assert accum * args.micro_bs * T == tpu, "tokens_per_update must be a multiple of micro_bs*seq_len"
    total_steps = int(args.total_tokens) // tpu
    decay_steps = int(args.decay_tokens) // tpu
    ckpt_every = max(1, int(args.ckpt_every_tokens) // tpu)
    keep_at = {int(t) // tpu for t in args.keep_resume_at}

    torch.manual_seed(args.seed)
    model = TinyLM(cfg).to(dev)
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": float(tc["weight_decay"])},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=float(tc["lr"]), betas=(float(tc["beta1"]), float(tc["beta2"])), fused=True)
    step = 0
    hist: list[dict] = []
    if args.resume:
        st = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        hist = st.get("hist", [])
        print(f"resumed from {args.resume} at step {step} ({step * tpu:,} tokens)", flush=True)

    stream = TokenStream(args.data_dir, T, args.micro_bs)
    assert total_steps * tpu <= stream.total, f"need {total_steps * tpu:,} tokens, data has {stream.total:,}"
    fwd = torch.compile(model) if args.compile else model
    val_dir = args.val_dir or args.data_dir
    ck_dir = args.run_dir / "checkpoints" / "developmental"
    ck_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))

    def save(step_):
        name = f"round_{step_:04d}_tokens_{step_ * tpu:010d}"
        sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
        save_file(sd, str(ck_dir / f"{name}.safetensors"))
        rec = {"step": step_, "tokens": step_ * tpu, "val": val_losses(model, val_dir, T, dev),
               "elapsed_s": round(time.time() - t0, 1)}
        hist.append(rec)
        (ck_dir / f"{name}.json").write_text(json.dumps(rec, indent=1))
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step_, "hist": hist}
        torch.save(state, args.run_dir / "resume_latest.pt")
        if step_ in keep_at:
            torch.save(state, args.run_dir / f"resume_tokens_{step_ * tpu:010d}.pt")
        (args.run_dir / "history.json").write_text(json.dumps(hist, indent=1))
        print(f"[ckpt] step {step_} tokens {step_ * tpu:,} val {rec['val']}", flush=True)

    model.train()
    t0 = time.time()
    if step == 0 and args.max_steps is None:
        save(0)
    t_log, tok_log = time.time(), 0
    while step < total_steps and (args.max_steps is None or step < args.max_steps):
        if args.cosine_total_tokens > 0:
            lr = get_lr(step, int(args.cosine_total_tokens) // tpu, float(tc["lr"]), float(tc["min_lr"]), args.warmup_steps)
        else:
            lr = lr_at(step, total_steps, float(tc["lr"]), float(tc["min_lr"]), args.warmup_steps, decay_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        base = step * tpu
        loss_acc = torch.zeros((), device=dev)
        for a in range(accum):
            x, y = stream.micro_batch(base + a * args.micro_bs * T, dev)
            mask = build_doc_causal_mask(x, cfg.eos_token_id)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = fwd(x, attn_mask=mask)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1)) / accum
            loss.backward()
            loss_acc += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]))
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok_log += tpu
        if step % args.log_every == 0:
            dt = time.time() - t_log
            print(f"step {step}/{total_steps} | loss {float(loss_acc):.4f} | lr {lr:.2e} | "
                  f"{tok_log / dt:,.0f} tok/s | {step * tpu / 1e6:.1f}M tok", flush=True)
            t_log, tok_log = time.time(), 0
        if args.max_steps is None and (step % ckpt_every == 0 or step == total_steps):
            save(step)
    print(f"done: {step} steps, {step * tpu:,} tokens, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
