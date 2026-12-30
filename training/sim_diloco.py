"""CIRCUIT_DYNAMICS_PLAN E2: DiLoCo simulated on one GPU, same algorithm as distributed/ (Track 2).

Per outer round, each of K workers starts from the global weights, runs H inner AdamW steps (its own AdamW state,
kept across rounds as in distributed/diloco_worker.py), and returns delta = theta_global - theta_local. The deltas
are averaged and applied with outer Nesterov momentum exactly as distributed/diloco_coordinator.py:
    v <- mu v + avg_delta;  theta <- theta - lr_out (avg_delta + mu v)

Data: at sequential inner step s, worker w reads the 16,384-token block (s*K + w) of the stream, so the K workers
together read exactly the tokens a K*16,384-token-batch AdamW run (train_local_gpu.py --tokens-per-update 131072)
reads at its step s. Only the optimisation differs from that run.

Checkpoints use train_local_gpu.py's names (tokens = rounds * K * H * 16,384), evaluable by eval_track2.py.

usage: PYTHONPATH=. .venv-gpu/bin/python training/sim_diloco.py --data-dir data/artifacts_local_py20 \
    --run-dir runs/e2-sim-diloco-s42 --rounds 55 [--cosine]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file

from model.config import ModelConfig
from model.transformer import TinyLM, build_doc_causal_mask
from training.optimizer import get_lr
from training.train_local_gpu import TokenStream, val_losses

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "configs/tinylm_25m_diloco.yaml")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=55)
    ap.add_argument("--ckpt-every-rounds", type=int, default=2)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--cosine", action="store_true", help="Track 2's cosine inner LR over rounds*H steps (else constant after warmup)")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    cfg_all = yaml.safe_load(args.config.read_text())
    cfg = ModelConfig.from_dict(cfg_all["model"])
    tc, dc = cfg_all["training"], cfg_all["diloco"]
    K, H = int(dc["num_workers"]), int(dc["inner_steps"])
    mu, lr_out = float(dc["outer_momentum"]), float(dc["outer_lr"])
    T, tpu = cfg.seq_len, int(tc["tokens_per_update"])
    accum = tpu // (args.micro_bs * T)
    peak, min_lr, warm = float(tc["lr"]), float(tc["min_lr"]), int(tc["warmup_steps"])
    total_inner = args.rounds * H

    torch.manual_seed(args.seed)
    model = TinyLM(cfg).to(dev)
    params = [p for p in model.parameters()]

    def make_opt():
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        return torch.optim.AdamW([{"params": decay, "weight_decay": float(tc["weight_decay"])},
                                  {"params": no_decay, "weight_decay": 0.0}],
                                 lr=peak, betas=(float(tc["beta1"]), float(tc["beta2"])), fused=True)
    opts = [make_opt() for _ in range(K)]  # same param objects, separate AdamW state per worker
    glob = [p.detach().clone() for p in params]
    vel = [torch.zeros_like(p) for p in params]
    acc = [torch.zeros_like(p) for p in params]

    stream = TokenStream(args.data_dir, T, args.micro_bs)
    assert args.rounds * H * K * tpu <= stream.total
    fwd = torch.compile(model) if args.compile else model
    ck_dir = args.run_dir / "checkpoints" / "developmental"
    ck_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    hist, t0 = [], time.time()

    def save(rnd):
        with torch.no_grad():
            for p, g in zip(params, glob):
                p.copy_(g)
        tokens = rnd * H * K * tpu
        name = f"round_{rnd * H:04d}_tokens_{tokens:010d}"  # "round" = sequential inner steps, as E1's runs
        sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
        save_file(sd, str(ck_dir / f"{name}.safetensors"))
        rec = {"outer_round": rnd, "inner_steps": rnd * H, "tokens": tokens,
               "val": val_losses(model, args.data_dir, T, dev), "elapsed_s": round(time.time() - t0, 1)}
        hist.append(rec)
        (args.run_dir / "history.json").write_text(json.dumps(hist, indent=1))
        print(f"[ckpt] round {rnd} tokens {tokens:,} val {rec['val']}", flush=True)

    save(0)
    model.train()
    for rnd in range(args.rounds):
        for a in acc:
            a.zero_()
        losses = []
        for w in range(K):
            with torch.no_grad():
                for p, g in zip(params, glob):
                    p.copy_(g)
            opt = opts[w]
            for i in range(H):
                s = rnd * H + i
                lr = get_lr(s, total_inner, peak, min_lr, warm) if args.cosine else peak * min(1.0, (s + 1) / warm)
                for g_ in opt.param_groups:
                    g_["lr"] = lr
                base = (s * K + w) * tpu
                loss_acc = torch.zeros((), device=dev)
                for m in range(accum):
                    x, y = stream.micro_batch(base + m * args.micro_bs * T, dev)
                    mask = build_doc_causal_mask(x, cfg.eos_token_id)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, _ = fwd(x, attn_mask=mask)
                    loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1)) / accum
                    loss.backward()
                    loss_acc += loss.detach()
                torch.nn.utils.clip_grad_norm_(params, float(tc["grad_clip"]))
                opt.step()
                opt.zero_grad(set_to_none=True)
            losses.append(float(loss_acc))
            with torch.no_grad():
                for a, g, p in zip(acc, glob, params):
                    a.add_(g - p)
        with torch.no_grad():
            for a, v, g in zip(acc, vel, glob):
                a.div_(K)
                v.mul_(mu).add_(a)
                g.sub_(a + mu * v, alpha=lr_out)
        print(f"round {rnd + 1}/{args.rounds} | worker loss {sum(losses) / K:.4f} | lr {lr:.2e} | "
              f"{(rnd + 1) * H * K * tpu / 1e6:.1f}M tok | {time.time() - t0:.0f}s", flush=True)
        if (rnd + 1) % args.ckpt_every_rounds == 0 or rnd + 1 == args.rounds:
            save(rnd + 1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
