"""DiLoCo Worker: runs H local AdamW steps (with local 4x3 Gloo DDP) and syncs with Coordinator."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import save as save_safetensors_bytes

from data.dataset import MemmapDataset
from model.config import ModelConfig
from model.transformer import TinyLM
from training.optimizer import build_optimizer, get_lr


def _http_request(
    url: str,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    retries: int = 8,
) -> tuple[dict[str, str], bytes]:
    hdrs = headers or {}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
            with urllib.request.urlopen(req, timeout=180) as resp:
                return dict(resp.headers), resp.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            wait = min(30, 2**attempt)
            print(f"[Worker HTTP] {method} {url} failed ({e}); retry in {wait}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed HTTP {method} {url} after {retries} retries")


def _worker_rank(
    rank: int,
    world_size: int,
    threads_per_rank: int,
    config: dict[str, Any],
    worker_id: str,
    shard_path: str,
    coordinator_url: str,
    auth_token: str,
    inner_steps: int,
    master_port: int,
) -> None:
    is_ddp = world_size > 1
    is_master = rank == 0
    torch.set_num_threads(threads_per_rank)

    if is_ddp:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        dist.init_process_group("gloo", rank=rank, world_size=world_size)

    try:
        model_cfg = ModelConfig.from_dict(config["model"])
        train_cfg = config["training"]
        dc = config["diloco"]
        doc_masking = bool(config["data"].get("doc_masking", True))

        ds = MemmapDataset(Path(shard_path), seq_len=model_cfg.seq_len)
        tokens_per_update = int(train_cfg["tokens_per_update"])
        micro_bs = int(train_cfg["micro_batch_size"])
        grad_accum = tokens_per_update // (micro_bs * model_cfg.seq_len * world_size)
        seqs_per_update = tokens_per_update // model_cfg.seq_len
        total_local_steps = int(dc["total_outer_rounds"]) * inner_steps
        grad_clip = float(train_cfg["grad_clip"])

        base_model = TinyLM(model_cfg)
        model: torch.nn.Module = (
            torch.nn.parallel.DistributedDataParallel(base_model) if is_ddp else base_model
        )
        optimizer = build_optimizer(
            base_model,
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            betas=(float(train_cfg["beta1"]), float(train_cfg["beta2"])),
        )
        auth_hdr = {"X-DiLoCo-Token": auth_token} if auth_token else {}

        while True:
            # 1. Rank 0 checks status & downloads global weights
            stop_flag = 0
            round_id = 0
            if is_master:
                _, body = _http_request(f"{coordinator_url}/status", headers=auth_hdr)
                status = json.loads(body.decode("utf-8"))
                if status["done"]:
                    stop_flag = 1
                else:
                    hdrs, w_bytes = _http_request(f"{coordinator_url}/weights", headers=auth_hdr)
                    round_id = int(hdrs["X-Round-Id"])
                    global_tensors = load_safetensors_bytes(w_bytes)
                    with torch.no_grad():
                        for name, p in base_model.named_parameters():
                            p.copy_(global_tensors[name])

            if is_ddp:
                t_meta = torch.tensor([stop_flag, round_id], dtype=torch.int64)
                dist.broadcast(t_meta, src=0)
                stop_flag, round_id = int(t_meta[0].item()), int(t_meta[1].item())
                if stop_flag == 0:
                    for p in base_model.parameters():
                        dist.broadcast(p.data, src=0)

            if stop_flag == 1:
                if is_master:
                    print(f"[Worker {worker_id}] Coordinator signaled done. Exiting.", flush=True)
                break

            # Save snapshot of theta_global on rank 0 to compute delta = theta_global - theta_local
            theta_start = (
                {n: p.detach().clone() for n, p in base_model.named_parameters()}
                if is_master
                else None
            )

            # 2. Run H local AdamW steps
            model.train()
            t0 = time.perf_counter()
            losses: list[float] = []
            for local_i in range(inner_steps):
                global_local_step = round_id * inner_steps + local_i
                lr = get_lr(
                    step=global_local_step,
                    total_steps=total_local_steps,
                    peak_lr=float(train_cfg["lr"]),
                    min_lr=float(train_cfg["min_lr"]),
                    warmup_steps=int(train_cfg["warmup_steps"]),
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                base_seq_idx = global_local_step * seqs_per_update
                for micro in range(grad_accum):
                    seq_idx = base_seq_idx + (micro * world_size + rank) * micro_bs
                    x, y = ds.get_batch_by_index(seq_idx, micro_bs)
                    if is_ddp and micro < grad_accum - 1:
                        with model.no_sync():
                            _, loss = model(x, targets=y, doc_masking=doc_masking)
                            (loss / grad_accum).backward()
                    else:
                        _, loss = model(x, targets=y, doc_masking=doc_masking)
                        (loss / grad_accum).backward()
                    step_loss += float(loss.item()) / grad_accum

                if is_ddp:
                    lt = torch.tensor(step_loss, dtype=torch.float64)
                    dist.all_reduce(lt, op=dist.ReduceOp.AVG)
                    step_loss = float(lt.item())

                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                losses.append(step_loss)

            dt = time.perf_counter() - t0
            round_tokens = inner_steps * tokens_per_update
            avg_loss = sum(losses) / len(losses)

            # 3. Rank 0 submits pseudo-gradient delta and waits for next outer round
            if is_master:
                assert theta_start is not None
                deltas = {
                    n: (theta_start[n] - p.detach()).cpu()
                    for n, p in base_model.named_parameters()
                }
                delta_bytes = save_safetensors_bytes(deltas)
                print(
                    f"[Worker {worker_id}] Round {round_id} done: {inner_steps} steps "
                    f"({round_tokens/dt:,.0f} tok/s) | loss={avg_loss:.4f} | uploading {len(delta_bytes)/1e6:.1f} MB",
                    flush=True,
                )
                hdrs = {
                    **auth_hdr,
                    "X-Worker-Id": worker_id,
                    "X-Round-Id": str(round_id),
                    "X-Tokens-Trained": str(round_tokens),
                    "X-Train-Loss": f"{avg_loss:.6f}",
                }
                _, res_body = _http_request(
                    f"{coordinator_url}/submit_delta",
                    method="POST",
                    data=delta_bytes,
                    headers=hdrs,
                )
                res = json.loads(res_body.decode("utf-8"))
                # Poll until coordinator advances round_id (or finishes)
                while not res.get("done") and int(res.get("round_id", round_id)) == round_id:
                    time.sleep(3.0)
                    _, st_body = _http_request(f"{coordinator_url}/status", headers=auth_hdr)
                    res = json.loads(st_body.decode("utf-8"))

            if is_ddp:
                dist.barrier()
    finally:
        if is_ddp:
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="DiLoCo Worker (local DDP + HTTP outer sync)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--shard", required=True)
    parser.add_argument("--coordinator-url", required=True)
    parser.add_argument("--ddp-ranks", type=int, default=4)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--inner-steps", type=int, default=None)
    parser.add_argument("--master-port", type=int, default=29561)
    parser.add_argument("--auth-token", default=os.environ.get("DILOCO_TOKEN", ""))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    inner_steps = args.inner_steps or int(config["diloco"]["inner_steps"])
    if args.ddp_ranks <= 1:
        _worker_rank(
            0, 1, args.threads, config, args.worker_id, args.shard,
            args.coordinator_url.rstrip("/"), args.auth_token, inner_steps, args.master_port,
        )
    else:
        mp.spawn(
            _worker_rank,
            args=(
                args.ddp_ranks, args.threads, config, args.worker_id, args.shard,
                args.coordinator_url.rstrip("/"), args.auth_token, inner_steps, args.master_port,
            ),
            nprocs=args.ddp_ranks,
            join=True,
        )


if __name__ == "__main__":
    main()
