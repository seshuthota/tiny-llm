"""Track 3B decisive test: does 6-op state tracking become learnable with UNLIMITED fresh data?

Identical model, optimizer and validation set to the depth sweep's 4-layer / 6-op runs
(configs/track3_state_tracking.yaml, val = StateTrackingDataset(seed=seed+10_000)), but every training batch is
newly generated, so memorization is impossible. Logs train-batch accuracy, val accuracy and val accuracy by
dependency depth (see scripts/run_track3_depth_sweep.py) every `--eval-every` steps.

  * learns 6 ops at 4 layers  -> the fixed-dataset failure was data/memorization, not a depth barrier
  * still stuck at ~0.20     -> optimization difficulty at this chain length (try curriculum / intermediate supervision)

Usage: PYTHONPATH=. .venv-gpu/bin/python scripts/run_track3_fresh_data.py --device cuda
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

from data.synthetic_tasks import StateTrackingDataset
from model.config import ModelConfig
from model.transformer import TinyLM
from scripts.run_track3_depth_sweep import breakdown, dependency_depths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-ops", type=int, default=6)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--chunk-batches", type=int, default=50, help="batches generated per data refill")
    ap.add_argument("--out", default="results_track3/fresh_data.json")
    ap.add_argument("--save-every", type=int, default=0, help="save a checkpoint every N steps (0 = never)")
    ap.add_argument("--save-dir", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path("configs/track3_state_tracking.yaml").read_text())
    t, tc = cfg["task"], cfg["training"]
    n_vars, n_vals, bs = int(t["n_vars"]), int(t["n_vals"]), int(tc["batch_size"])
    torch.manual_seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    val = StateTrackingDataset(n_samples=int(t["val_samples"]), n_vars=n_vars, n_vals=n_vals,
                               n_ops=args.n_ops, seed=args.seed + 10_000)
    val_depths = dependency_depths(val, n_vars)
    val_set = {tuple(r) for r in val.inputs.tolist()}

    mcfg = dict(cfg["model"], vocab_size=val.vocab.vocab_size, n_layer=args.n_layer,
                seq_len=max(int(cfg["model"]["seq_len"]), 4 * n_vars + 4 * args.n_ops + 2))
    model = TinyLM(ModelConfig.from_dict(mcfg)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]),
                            betas=(float(tc["beta1"]), float(tc["beta2"])), weight_decay=float(tc["weight_decay"]))

    chunk_seed = 1_000_000 + args.seed * 100_000  # far from the val seed and the fixed-train seed
    buf_x = buf_y = None
    pos = 0
    leaked = 0
    hist, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        if buf_x is None or pos + bs > len(buf_y):
            ds = StateTrackingDataset(n_samples=bs * args.chunk_batches, n_vars=n_vars, n_vals=n_vals,
                                      n_ops=args.n_ops, seed=chunk_seed)
            chunk_seed += 1
            leaked += sum(tuple(r) in val_set for r in ds.inputs.tolist())
            buf_x, buf_y, pos = ds.inputs.to(dev), ds.targets.to(dev), 0
        xb, yb = buf_x[pos:pos + bs], buf_y[pos:pos + bs]
        pos += bs
        model.train()
        logits, _ = model(xb)
        loss = F.cross_entropy(logits[:, -1], yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]))
        opt.step()
        if args.save_every and (step == 1 or step % args.save_every == 0):
            sd = Path(args.save_dir); sd.mkdir(parents=True, exist_ok=True)
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                      str(sd / f"step_{step:06d}.safetensors"))
            if step == 1:
                (sd / "model_config.json").write_text(json.dumps(mcfg, indent=1))
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            tr_acc = float((logits[:, -1].argmax(-1) == yb).float().mean())
            by = breakdown(model, val, val_depths, dev)
            va = sum(v["acc"] * v["n"] for v in by.values()) / sum(v["n"] for v in by.values())
            rec = {"step": step, "train_batch_loss": round(loss.item(), 4), "train_batch_acc": round(tr_acc, 4),
                   "val_acc": round(va, 4), "val_acc_by_dependency_depth": by,
                   "samples_seen": step * bs, "elapsed_s": round(time.time() - t0, 1)}
            hist.append(rec)
            print(f"step {step:6d} | batch loss {loss.item():.3f} acc {tr_acc:.3f} | val {va:.3f} | "
                  + " ".join(f"d{d}={v['acc']:.2f}" for d, v in by.items() if v["n"] >= 20), flush=True)

    out = {"n_layer": args.n_layer, "n_ops": args.n_ops, "steps": args.steps, "seed": args.seed,
           "batch_size": bs, "samples_seen": args.steps * bs,
           "train_samples_identical_to_a_val_sample": leaked, "history": hist}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}; training samples identical to a val sample: {leaked}")


if __name__ == "__main__":
    main()
