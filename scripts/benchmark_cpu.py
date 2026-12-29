"""Phase 0 CPU throughput & precision benchmark for Maritime TinyLM v1."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

from model.config import ModelConfig
from model.transformer import TinyLM
from training.optimizer import build_optimizer

MARITIME_XLARGE_USD_PER_HR = 0.176  # 16 vCPU, 32 GB RAM


@dataclass
class BenchResult:
    label: str
    threads: int
    micro_batch_size: int
    seq_len: int
    precision: str
    compile_model: bool
    doc_masking: bool
    tok_per_s: float
    ms_per_micro_step: float
    hours_50m: float
    hours_100m: float
    cost_50m_usd: float
    cost_100m_usd: float
    final_loss: float
    error: str | None = None


def detect_cpu_info() -> dict[str, object]:
    info: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "mkldnn_enabled": torch.backends.mkldnn.is_available(),
        "openmp_enabled": torch.backends.openmp.is_available(),
    }
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        flags = ""
        for line in out.splitlines():
            if line.startswith("Model name:"):
                info["model_name"] = line.split(":", 1)[1].strip()
            elif line.startswith("Core(s) per socket:"):
                info["cores_per_socket"] = line.split(":", 1)[1].strip()
            elif line.startswith("Flags:"):
                flags = line.split(":", 1)[1].strip()
        flag_set = set(flags.split())
        info["isa_flags"] = {
            "avx2": "avx2" in flag_set,
            "fma": "fma" in flag_set,
            "avx512f": "avx512f" in flag_set,
            "avx512_bf16": "avx512_bf16" in flag_set,
            "amx_bf16": "amx_bf16" in flag_set,
            "avx_vnni": "avx_vnni" in flag_set,
        }
    except Exception:
        pass
    return info


def run_one(
    model_cfg: ModelConfig,
    label: str,
    threads: int,
    micro_batch_size: int,
    precision: str,
    compile_model: bool,
    doc_masking: bool,
    warmup_steps: int,
    bench_steps: int,
) -> BenchResult:
    torch.set_num_threads(threads)
    torch.manual_seed(42)

    try:
        model: torch.nn.Module = TinyLM(model_cfg)
        optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.1)
        if compile_model:
            model = torch.compile(model)

        use_bf16 = precision == "bf16"
        # Synthetic batch with ~2% EOS tokens to exercise document-boundary masking realistically
        x = torch.randint(1, model_cfg.vocab_size, (micro_batch_size, model_cfg.seq_len))
        eos_mask = torch.rand_like(x, dtype=torch.float32) < 0.01
        x[eos_mask] = model_cfg.eos_token_id
        y = torch.randint(0, model_cfg.vocab_size, (micro_batch_size, model_cfg.seq_len))

        model.train()
        last_loss = 0.0

        # Warmup (includes compile time if compile_model=True)
        for _ in range(warmup_steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, targets=y, doc_masking=doc_masking)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            last_loss = float(loss.item())

        t0 = time.perf_counter()
        for _ in range(bench_steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, targets=y, doc_masking=doc_masking)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            last_loss = float(loss.item())
        dt = time.perf_counter() - t0

        total_tokens = bench_steps * micro_batch_size * model_cfg.seq_len
        tok_per_s = total_tokens / max(dt, 1e-6)
        ms_per_step = (dt / bench_steps) * 1000.0
        hours_50m = 50_000_000 / tok_per_s / 3600.0
        hours_100m = 100_000_000 / tok_per_s / 3600.0

        return BenchResult(
            label=label,
            threads=threads,
            micro_batch_size=micro_batch_size,
            seq_len=model_cfg.seq_len,
            precision=precision,
            compile_model=compile_model,
            doc_masking=doc_masking,
            tok_per_s=tok_per_s,
            ms_per_micro_step=ms_per_step,
            hours_50m=hours_50m,
            hours_100m=hours_100m,
            cost_50m_usd=hours_50m * MARITIME_XLARGE_USD_PER_HR,
            cost_100m_usd=hours_100m * MARITIME_XLARGE_USD_PER_HR,
            final_loss=last_loss,
        )
    except Exception as exc:
        return BenchResult(
            label=label,
            threads=threads,
            micro_batch_size=micro_batch_size,
            seq_len=model_cfg.seq_len,
            precision=precision,
            compile_model=compile_model,
            doc_masking=doc_masking,
            tok_per_s=0.0,
            ms_per_micro_step=0.0,
            hours_50m=0.0,
            hours_100m=0.0,
            cost_50m_usd=0.0,
            cost_100m_usd=0.0,
            final_loss=0.0,
            error=str(exc),
        )


def _ddp_worker(
    rank: int,
    world_size: int,
    threads_per_rank: int,
    bs_per_rank: int,
    precision: str,
    doc_masking: bool,
    warmup_steps: int,
    bench_steps: int,
    model_cfg_dict: dict[str, object],
    return_dict: dict[str, object],
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29511"
    torch.set_num_threads(threads_per_rank)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        cfg = ModelConfig.from_dict(model_cfg_dict)
        torch.manual_seed(42 + rank)
        model = torch.nn.parallel.DistributedDataParallel(TinyLM(cfg))
        optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.1)
        use_bf16 = precision == "bf16"
        x = torch.randint(1, cfg.vocab_size, (bs_per_rank, cfg.seq_len))
        x[torch.rand_like(x, dtype=torch.float32) < 0.01] = cfg.eos_token_id
        y = torch.randint(0, cfg.vocab_size, (bs_per_rank, cfg.seq_len))

        last_loss = 0.0
        for _ in range(warmup_steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, targets=y, doc_masking=doc_masking)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            last_loss = float(loss.item())

        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(bench_steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, targets=y, doc_masking=doc_masking)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            last_loss = float(loss.item())
        dist.barrier()
        dt = time.perf_counter() - t0

        if rank == 0:
            total_tokens = bench_steps * world_size * bs_per_rank * cfg.seq_len
            return_dict["tok_per_s"] = total_tokens / max(dt, 1e-6)
            return_dict["ms_per_step"] = (dt / bench_steps) * 1000.0
            return_dict["final_loss"] = last_loss
    finally:
        dist.destroy_process_group()


def run_ddp(
    model_cfg: ModelConfig,
    label: str,
    world_size: int,
    threads_per_rank: int,
    bs_per_rank: int,
    precision: str,
    doc_masking: bool,
    warmup_steps: int,
    bench_steps: int,
) -> BenchResult:
    try:
        mgr = mp.Manager()
        rd = mgr.dict()
        mp.spawn(
            _ddp_worker,
            args=(
                world_size,
                threads_per_rank,
                bs_per_rank,
                precision,
                doc_masking,
                warmup_steps,
                bench_steps,
                model_cfg.__dict__,
                rd,
            ),
            nprocs=world_size,
            join=True,
        )
        tok_per_s = float(rd["tok_per_s"])
        hours_50m = 50_000_000 / tok_per_s / 3600.0
        hours_100m = 100_000_000 / tok_per_s / 3600.0
        return BenchResult(
            label=label,
            threads=world_size * threads_per_rank,
            micro_batch_size=world_size * bs_per_rank,
            seq_len=model_cfg.seq_len,
            precision=precision,
            compile_model=False,
            doc_masking=doc_masking,
            tok_per_s=tok_per_s,
            ms_per_micro_step=float(rd["ms_per_step"]),
            hours_50m=hours_50m,
            hours_100m=hours_100m,
            cost_50m_usd=hours_50m * MARITIME_XLARGE_USD_PER_HR,
            cost_100m_usd=hours_100m * MARITIME_XLARGE_USD_PER_HR,
            final_loss=float(rd["final_loss"]),
        )
    except Exception as exc:
        return BenchResult(
            label=label,
            threads=world_size * threads_per_rank,
            micro_batch_size=world_size * bs_per_rank,
            seq_len=model_cfg.seq_len,
            precision=precision,
            compile_model=False,
            doc_masking=doc_masking,
            tok_per_s=0.0,
            ms_per_micro_step=0.0,
            hours_50m=0.0,
            hours_100m=0.0,
            cost_50m_usd=0.0,
            cost_100m_usd=0.0,
            final_loss=0.0,
            error=str(exc),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TinyLM CPU training throughput")
    parser.add_argument("--config", default="configs/tinylm_9m.yaml")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--include-compile", action="store_true")
    parser.add_argument("--include-ddp", action="store_true")
    parser.add_argument("--output", default="results/benchmark_cpu.json")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_cfg = ModelConfig.from_dict(cfg["model"])

    cpu_info = detect_cpu_info()
    print("=== CPU & Environment ===", flush=True)
    print(json.dumps(cpu_info, indent=2), flush=True)

    raw_model = TinyLM(model_cfg)
    print(
        f"\nModel: {raw_model.num_parameters():,} params "
        f"({raw_model.num_parameters(non_embedding=True):,} non-emb), seq_len={model_cfg.seq_len}",
        flush=True,
    )

    max_threads = os.cpu_count() or 8
    thread_candidates = sorted({t for t in (4, 8, 12, max_threads) if t <= max_threads})
    isa = cpu_info.get("isa_flags", {}) if isinstance(cpu_info.get("isa_flags"), dict) else {}
    has_hw_bf16 = bool(isa.get("avx512_bf16") or isa.get("amx_bf16"))

    configs_to_test: list[tuple[str, int, int, str, bool, bool]] = []
    for t in thread_candidates:
        configs_to_test.append((f"fp32_eager_t{t}_bs16_docmask", t, 16, "fp32", False, True))
    configs_to_test.append((f"fp32_eager_t{max_threads}_bs8_docmask", max_threads, 8, "fp32", False, True))
    configs_to_test.append((f"fp32_eager_t{max_threads}_bs32_docmask", max_threads, 32, "fp32", False, True))
    configs_to_test.append((f"fp32_eager_t{max_threads}_bs16_nodocmask", max_threads, 16, "fp32", False, False))
    if has_hw_bf16:
        configs_to_test.append((f"bf16_eager_t{max_threads}_bs16_docmask", max_threads, 16, "bf16", False, True))
        configs_to_test.append((f"bf16_eager_t{max_threads}_bs32_docmask", max_threads, 32, "bf16", False, True))
    if args.include_compile:
        configs_to_test.append((f"fp32_compile_t{max_threads}_bs16_docmask", max_threads, 16, "fp32", True, True))
        if has_hw_bf16:
            configs_to_test.append((f"bf16_compile_t{max_threads}_bs16_docmask", max_threads, 16, "bf16", True, True))

    results: list[BenchResult] = []
    print(
        f"\n{'Label':<38} | {'tok/s':>8} | {'ms/step':>8} | {'50M (h)':>7} | {'100M (h)':>8} | {'100M $':>7}",
        flush=True,
    )
    print("-" * 92, flush=True)
    for label, threads, bs, prec, comp, doc_mask in configs_to_test:
        res = run_one(
            model_cfg,
            label=label,
            threads=threads,
            micro_batch_size=bs,
            precision=prec,
            compile_model=comp,
            doc_masking=doc_mask,
            warmup_steps=args.warmup,
            bench_steps=args.steps,
        )
        results.append(res)
        if res.error:
            print(f"{label:<38} | ERROR: {res.error}", flush=True)
        else:
            print(
                f"{label:<38} | {res.tok_per_s:8,.0f} | {res.ms_per_micro_step:8.1f} | "
                f"{res.hours_50m:7.1f} | {res.hours_100m:8.1f} | ${res.cost_100m_usd:6.2f}",
                flush=True,
            )

    if args.include_ddp and max_threads >= 8:
        ddp_specs = [
            (2, max_threads // 2, 16, "fp32"),
            (4, max_threads // 4, 8, "fp32"),
        ]
        if has_hw_bf16:
            ddp_specs.append((2, max_threads // 2, 16, "bf16"))
            ddp_specs.append((4, max_threads // 4, 8, "bf16"))
        for ws, tpr, bs_r, prec in ddp_specs:
            label = f"ddp_{prec}_w{ws}xt{tpr}_bs{bs_r}_docmask"
            res = run_ddp(
                model_cfg,
                label=label,
                world_size=ws,
                threads_per_rank=tpr,
                bs_per_rank=bs_r,
                precision=prec,
                doc_masking=True,
                warmup_steps=args.warmup,
                bench_steps=args.steps,
            )
            results.append(res)
            if res.error:
                print(f"{label:<38} | ERROR: {res.error}", flush=True)
            else:
                print(
                    f"{label:<38} | {res.tok_per_s:8,.0f} | {res.ms_per_micro_step:8.1f} | "
                    f"{res.hours_50m:7.1f} | {res.hours_100m:8.1f} | ${res.cost_100m_usd:6.2f}",
                    flush=True,
                )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "cpu_info": cpu_info,
                "model_params": raw_model.num_parameters(),
                "results": [asdict(r) for r in results],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
