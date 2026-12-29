"""Main CPU training loop for Maritime TinyLM v1 (supports single-process & Gloo DDP)."""

from __future__ import annotations

import argparse
import os
import random
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

from data.dataset import MemmapDataset
from model.config import ModelConfig
from model.transformer import TinyLM
from training.checkpoint import (
    find_latest_resume_checkpoint,
    load_resume_checkpoint,
    save_developmental_checkpoint,
    save_resume_checkpoint,
)
from training.logger import JSONLLogger
from training.optimizer import build_optimizer, get_lr


class GracefulExit:
    def __init__(self) -> None:
        self.should_stop = False
        signal.signal(signal.SIGTERM, self._handler)
        signal.signal(signal.SIGINT, self._handler)

    def _handler(self, signum: int, _frame: Any) -> None:
        print(f"\n[SIGNAL] Received signal {signum}; saving checkpoint after current step...", flush=True)
        self.should_stop = True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _unwrap(model: torch.nn.Module) -> TinyLM:
    m = model
    if hasattr(m, "module"):
        m = m.module  # type: ignore[assignment]
    if hasattr(m, "_orig_mod"):
        m = m._orig_mod  # type: ignore[assignment]
    return m  # type: ignore[return-value]


@torch.no_grad()
def evaluate_val_loss(
    model: torch.nn.Module,
    val_ds: MemmapDataset,
    batch_size: int,
    num_batches: int,
    doc_masking: bool,
    use_bf16: bool,
) -> float:
    raw = _unwrap(model)
    raw.eval()
    losses = []
    for i in range(num_batches):
        x, y = val_ds.get_batch_by_index(i * batch_size, batch_size)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = raw(x, targets=y, doc_masking=doc_masking)
        losses.append(float(loss.item()))
    raw.train()
    return float(np.mean(losses))


def _train_worker(
    rank: int,
    world_size: int,
    threads_per_rank: int | None,
    config: dict[str, Any],
    max_steps_override: int | None,
    master_port: int,
) -> None:
    is_ddp = world_size > 1
    is_master = rank == 0

    if threads_per_rank is not None:
        torch.set_num_threads(threads_per_rank)

    if is_ddp:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(master_port))
        dist.init_process_group("gloo", rank=rank, world_size=world_size)

    try:
        exp_cfg = config["experiment"]
        model_cfg = ModelConfig.from_dict(config["model"])
        data_cfg = config["data"]
        train_cfg = config["training"]

        # Same initial weights across all ranks
        seed_everything(int(exp_cfg["seed"]))
        hf_repo_id = os.environ.get("HF_REPO_ID", exp_cfg.get("hf_repo_id", ""))

        artifacts_dir = Path(data_cfg["artifacts_dir"])
        train_ds = MemmapDataset(artifacts_dir / "train.bin", seq_len=model_cfg.seq_len)
        val_ds = MemmapDataset(artifacts_dir / "val.bin", seq_len=model_cfg.seq_len)

        tokens_per_update = int(train_cfg["tokens_per_update"])
        micro_bs = int(train_cfg["micro_batch_size"])
        tokens_per_micro_all_ranks = micro_bs * model_cfg.seq_len * world_size
        if tokens_per_update % tokens_per_micro_all_ranks != 0:
            raise ValueError(
                f"tokens_per_update ({tokens_per_update}) must be divisible by "
                f"micro_batch_size * seq_len * world_size ({tokens_per_micro_all_ranks})"
            )
        grad_accum = tokens_per_update // tokens_per_micro_all_ranks
        total_steps = int(train_cfg["target_tokens"]) // tokens_per_update
        run_max_steps = max_steps_override if max_steps_override is not None else total_steps

        use_bf16 = str(train_cfg.get("precision", "fp32")).lower() == "bf16"
        doc_masking = bool(data_cfg.get("doc_masking", True))

        base_model = TinyLM(model_cfg)
        if is_master:
            print(
                f"Initialized TinyLM: {base_model.num_parameters():,} total params "
                f"({base_model.num_parameters(non_embedding=True):,} non-embedding) | "
                f"DDP world_size={world_size}, threads/rank={torch.get_num_threads()}, "
                f"micro_bs/rank={micro_bs}, grad_accum={grad_accum}",
                flush=True,
            )

        ckpt_dir = Path(train_cfg["checkpoints_dir"])
        results_dir = Path(train_cfg["results_dir"])
        logger = JSONLLogger(results_dir / "metrics.jsonl") if is_master else None

        optimizer = build_optimizer(
            base_model,
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            betas=(float(train_cfg["beta1"]), float(train_cfg["beta2"])),
        )

        start_step = 0
        tokens_seen = 0
        latest_resume = find_latest_resume_checkpoint(ckpt_dir)
        if latest_resume is not None:
            start_step, tokens_seen = load_resume_checkpoint(base_model, optimizer, latest_resume)
            if is_master:
                print(
                    f"Resumed from {latest_resume} at step={start_step}, tokens={tokens_seen:,}",
                    flush=True,
                )

        model: torch.nn.Module = base_model
        if bool(train_cfg.get("compile_model", False)):
            if is_master:
                print("Compiling model with torch.compile...", flush=True)
            model = torch.compile(model)
        if is_ddp:
            model = torch.nn.parallel.DistributedDataParallel(model)

        milestones = sorted(int(m) for m in train_cfg.get("developmental_milestones", []))
        saved_milestones = {m for m in milestones if m < tokens_seen}

        # Save 0M random initialization baseline if starting fresh
        if is_master and start_step == 0 and 0 in milestones and 0 not in saved_milestones:
            val_loss = evaluate_val_loss(
                model, val_ds, micro_bs, int(train_cfg["val_batches"]), doc_masking, use_bf16
            )
            save_developmental_checkpoint(
                _unwrap(model),
                ckpt_dir,
                tokens_seen=0,
                step=0,
                extra_meta={"val_loss": val_loss},
                hf_repo_id=hf_repo_id,
            )
            assert logger is not None
            logger.log({"event": "milestone", "step": 0, "tokens": 0, "val_loss": val_loss})
            saved_milestones.add(0)
            print(f"[MILESTONE] 0 tokens | val_loss={val_loss:.4f}", flush=True)

        if is_ddp:
            dist.barrier()

        killer = GracefulExit()
        model.train()
        t0 = time.perf_counter()
        log_interval = int(train_cfg["log_interval"])
        val_interval = int(train_cfg["val_interval"])
        resume_interval = int(train_cfg["resume_ckpt_interval"])
        keep_last = int(train_cfg.get("keep_last_resume_ckpts", 2))
        grad_clip = float(train_cfg["grad_clip"])

        seqs_per_update = tokens_per_update // model_cfg.seq_len

        for step in range(start_step, run_max_steps):
            lr = get_lr(
                step=step,
                total_steps=total_steps,
                peak_lr=float(train_cfg["lr"]),
                min_lr=float(train_cfg["min_lr"]),
                warmup_steps=int(train_cfg["warmup_steps"]),
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            base_seq_idx = step * seqs_per_update

            for micro in range(grad_accum):
                rank_seq_idx = base_seq_idx + (micro * world_size + rank) * micro_bs
                x, y = train_ds.get_batch_by_index(rank_seq_idx, micro_bs)
                sync_ctx = (
                    model.no_sync()
                    if (is_ddp and micro < grad_accum - 1)
                    else _nullcontext()
                )
                with sync_ctx:
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                        _, loss = model(x, targets=y, doc_masking=doc_masking)
                        scaled_loss = loss / grad_accum
                    scaled_loss.backward()
                accum_loss += float(loss.item()) / grad_accum

            if is_ddp:
                loss_t = torch.tensor(accum_loss, dtype=torch.float64)
                dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                accum_loss = float(loss_t.item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            optimizer.step()

            next_step = step + 1
            tokens_seen = next_step * tokens_per_update

            # Broadcast graceful shutdown flag from rank 0
            stop_now = killer.should_stop
            if is_ddp:
                stop_t = torch.tensor(1 if stop_now else 0, dtype=torch.int64)
                dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
                stop_now = int(stop_t.item()) > 0

            if is_master:
                assert logger is not None
                for m in milestones:
                    if m not in saved_milestones and tokens_seen >= m:
                        val_loss = evaluate_val_loss(
                            model, val_ds, micro_bs, int(train_cfg["val_batches"]), doc_masking, use_bf16
                        )
                        save_developmental_checkpoint(
                            _unwrap(model),
                            ckpt_dir,
                            tokens_seen=tokens_seen,
                            step=next_step,
                            extra_meta={"milestone_target": m, "val_loss": val_loss, "train_loss": accum_loss},
                            hf_repo_id=hf_repo_id,
                        )
                        logger.log(
                            {
                                "event": "milestone",
                                "milestone": m,
                                "step": next_step,
                                "tokens": tokens_seen,
                                "train_loss": accum_loss,
                                "val_loss": val_loss,
                            }
                        )
                        saved_milestones.add(m)
                        print(
                            f"[MILESTONE {m/1e6:.1f}M] step={next_step} tokens={tokens_seen:,} "
                            f"train_loss={accum_loss:.4f} val_loss={val_loss:.4f}",
                            flush=True,
                        )

                if next_step % log_interval == 0 or next_step == run_max_steps:
                    dt = time.perf_counter() - t0
                    steps_done = log_interval if next_step % log_interval == 0 else (next_step % log_interval)
                    tok_per_s = (steps_done * tokens_per_update) / max(dt, 1e-6)
                    t0 = time.perf_counter()
                    logger.log(
                        {
                            "event": "train",
                            "step": next_step,
                            "tokens": tokens_seen,
                            "loss": accum_loss,
                            "lr": lr,
                            "grad_norm": grad_norm,
                            "tok_per_s": tok_per_s,
                        }
                    )
                    print(
                        f"step {next_step:5d}/{total_steps} | tokens {tokens_seen/1e6:6.2f}M | "
                        f"loss {accum_loss:.4f} | lr {lr:.2e} | gn {grad_norm:.2f} | {tok_per_s:,.0f} tok/s",
                        flush=True,
                    )

                if next_step % val_interval == 0:
                    val_loss = evaluate_val_loss(
                        model, val_ds, micro_bs, int(train_cfg["val_batches"]), doc_masking, use_bf16
                    )
                    logger.log({"event": "val", "step": next_step, "tokens": tokens_seen, "val_loss": val_loss})
                    print(
                        f"[VAL] step {next_step} | tokens {tokens_seen/1e6:.2f}M | val_loss {val_loss:.4f}",
                        flush=True,
                    )

                if next_step % resume_interval == 0 or stop_now or next_step == run_max_steps:
                    p = save_resume_checkpoint(
                        _unwrap(model),
                        optimizer,
                        ckpt_dir,
                        step=next_step,
                        tokens_seen=tokens_seen,
                        config=config,
                        keep_last=keep_last,
                        hf_repo_id=hf_repo_id,
                    )
                    print(f"[CKPT] Saved resume checkpoint: {p}", flush=True)

            if stop_now:
                if is_master:
                    print("Graceful shutdown complete.", flush=True)
                break
    finally:
        if is_ddp:
            dist.destroy_process_group()


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None


def train(
    config: dict[str, Any],
    max_steps_override: int | None = None,
    ddp_ranks: int = 1,
    threads_per_rank: int | None = None,
    master_port: int = 29541,
) -> None:
    if ddp_ranks <= 1:
        _train_worker(0, 1, threads_per_rank, config, max_steps_override, master_port)
    else:
        mp.spawn(
            _train_worker,
            args=(ddp_ranks, threads_per_rank, config, max_steps_override, master_port),
            nprocs=ddp_ranks,
            join=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Maritime TinyLM v1")
    parser.add_argument("--config", default="configs/tinylm_9m.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--ddp-ranks", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--master-port", type=int, default=29541)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train(
        config,
        max_steps_override=args.max_steps,
        ddp_ranks=args.ddp_ranks,
        threads_per_rank=args.threads,
        master_port=args.master_port,
    )


if __name__ == "__main__":
    main()
