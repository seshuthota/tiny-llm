"""Track 3 Trainer: Synthetic Reasoning & Grokking (Modular Addition + Symbolic State Tracking).

Logs train/val loss & accuracy, Fourier key-frequency concentration (for mod-p grokking),
and saves developmental checkpoints around phase transitions.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from data.synthetic_tasks import ModularAdditionDataset, StateTrackingDataset
from model.config import ModelConfig
from model.transformer import TinyLM


@torch.no_grad()
def _fourier_top5_energy_frac(model: TinyLM, p: int) -> float:
    """Measure fraction of token-embedding energy concentrated in the top-5 DFT frequencies."""
    w = model.tok_emb.weight[:p].detach().float()  # (p, d_model)
    w = w - w.mean(dim=0, keepdim=True)
    fft = torch.fft.rfft(w, dim=0)  # (p//2 + 1, d_model)
    power = (fft.abs() ** 2).sum(dim=1)  # (p//2 + 1,)
    total = float(power[1:].sum().item())
    if total <= 0:
        return 0.0
    top5 = float(torch.topk(power[1:], k=min(5, len(power) - 1)).values.sum().item())
    return top5 / total


@torch.no_grad()
def evaluate_synthetic(
    model: TinyLM,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> tuple[float, float]:
    model.eval()
    dev = device or next(model.parameters()).device
    total_loss = 0.0
    total_correct = 0
    n = len(targets)
    for i in range(0, n, batch_size):
        xb = inputs[i : i + batch_size].to(dev)
        yb = targets[i : i + batch_size].to(dev)
        logits, _ = model(xb)
        last = logits[:, -1, :]
        total_loss += float(F.cross_entropy(last, yb, reduction="sum").item())
        total_correct += int((last.argmax(dim=-1) == yb).sum().item())
    model.train()
    return total_loss / n, total_correct / n


def run_synthetic_training(
    cfg: dict,
    max_steps_override: int | None = None,
    device_arg: str = "auto",
) -> dict:
    seed = int(cfg["experiment"].get("seed", 42))
    torch.manual_seed(seed)
    device = torch.device("cuda" if (device_arg == "auto" and torch.cuda.is_available()) else ("cpu" if device_arg == "auto" else device_arg))

    task = cfg["task"]["name"]
    if task == "modular_addition":
        p = int(cfg["task"].get("p", 97))
        train_frac = float(cfg["task"].get("train_frac", 0.35))
        train_ds = ModularAdditionDataset(p=p, train_frac=train_frac, split="train", seed=seed)
        val_ds = ModularAdditionDataset(p=p, train_frac=train_frac, split="val", seed=seed)
        vocab_size = train_ds.vocab.vocab_size
    elif task == "state_tracking":
        n_vars = int(cfg["task"].get("n_vars", 4))
        n_vals = int(cfg["task"].get("n_vals", 16))
        n_ops = int(cfg["task"].get("n_ops", 6))
        train_ds = StateTrackingDataset(
            n_samples=int(cfg["task"].get("train_samples", 40_000)),
            n_vars=n_vars,
            n_vals=n_vals,
            n_ops=n_ops,
            seed=seed,
        )
        val_ds = StateTrackingDataset(
            n_samples=int(cfg["task"].get("val_samples", 4_000)),
            n_vars=n_vars,
            n_vals=n_vals,
            n_ops=n_ops,
            seed=seed + 10_000,
        )
        vocab_size = train_ds.vocab.vocab_size
    else:
        raise ValueError(f"Unknown synthetic task: {task}")

    model_cfg_dict = dict(cfg["model"])
    model_cfg_dict["vocab_size"] = vocab_size
    model_cfg = ModelConfig.from_dict(model_cfg_dict)
    model = TinyLM(model_cfg).to(device)

    tcfg = cfg["training"]
    total_steps = max_steps_override or int(tcfg["total_steps"])
    batch_size = int(tcfg.get("batch_size", 512))
    eval_every = int(tcfg.get("eval_every", 100))
    save_steps = set(int(s) for s in tcfg.get("save_steps", []))
    out_dir = Path(tcfg.get("results_dir", f"results_track3/{task}"))
    ckpt_dir = Path(tcfg.get("checkpoints_dir", f"checkpoints_track3/{task}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg.get("lr", 1e-3)),
        betas=(float(tcfg.get("beta1", 0.9)), float(tcfg.get("beta2", 0.98))),
        weight_decay=float(tcfg.get("weight_decay", 1.0)),
    )

    full_batch = bool(tcfg.get("full_batch", False))
    train_inputs_dev = train_ds.inputs.to(device) if full_batch else None
    train_targets_dev = train_ds.targets.to(device) if full_batch else None
    loader = None if full_batch else DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    data_iter = iter(loader) if loader is not None else None

    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")
    t0 = time.perf_counter()
    last_record = {}

    for step in range(1, total_steps + 1):
        if full_batch:
            assert train_inputs_dev is not None and train_targets_dev is not None
            xb, yb = train_inputs_dev, train_targets_dev
        else:
            assert loader is not None and data_iter is not None
            try:
                xb, yb = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                xb, yb = next(data_iter)
            xb, yb = xb.to(device), yb.to(device)

        logits, _ = model(xb)
        loss = F.cross_entropy(logits[:, -1, :], yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if float(tcfg.get("grad_clip", 1.0)) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
        optimizer.step()

        if step == 1 or step % eval_every == 0 or step == total_steps:
            tr_loss, tr_acc = evaluate_synthetic(model, train_ds.inputs[:2048], train_ds.targets[:2048])
            va_loss, va_acc = evaluate_synthetic(model, val_ds.inputs, val_ds.targets)
            rec = {
                "step": step,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(va_loss, 5),
                "val_acc": round(va_acc, 4),
            }
            if task == "modular_addition":
                rec["fourier_top5_frac"] = round(_fourier_top5_energy_frac(model, int(cfg["task"].get("p", 97))), 4)
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            last_record = rec
            extra = f" | fourier5={rec['fourier_top5_frac']:.3f}" if "fourier_top5_frac" in rec else ""
            print(
                f"step {step:6d}/{total_steps} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} | "
                f"va_loss={va_loss:.4f} va_acc={va_acc:.3f}{extra}",
                flush=True,
            )

        if step in save_steps or step == total_steps:
            sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
            save_file(sd, str(ckpt_dir / f"step_{step:06d}.safetensors"))

    return last_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Track 3 synthetic reasoning / grokking model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(Path(args.config).read_text())
    run_synthetic_training(cfg, max_steps_override=args.max_steps, device_arg=args.device)


if __name__ == "__main__":
    main()
