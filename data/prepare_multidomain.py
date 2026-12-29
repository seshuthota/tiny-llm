"""Prepare 16k BPE tokenizer & disjoint uint16 shards for the 3-domain 47M DiLoCo mix.

Uses direct Parquet streaming via pyarrow.parquet.ParquetFile.iter_batches (<200 MB RAM,
~1.5-2M tok/s) to avoid HF datasets streaming memory leaks.

Domains (100% ungated, live-verified on HF Hub):
  - 45% HuggingFaceTB/smollm-corpus (cosmopedia-v2)
  - 35% HuggingFaceTB/smollm-corpus (fineweb-edu-dedup)
  - 20% Nan-Do/code-search-net-python
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from tqdm import tqdm

EOS_TOKEN = "<|endoftext|>"


def _iter_parquet_repo(
    repo_id: str,
    prefix: str,
    column: str,
    file_indices: list[int] | None = None,
    loop: bool = False,
) -> Iterator[str]:
    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files(repo_id, repo_type="dataset")
        if f.startswith(prefix) and f.endswith(".parquet")
    )
    if file_indices is not None:
        files = [files[i] for i in file_indices if i < len(files)]

    n_pass = 0
    while True:
        n_pass += 1
        if n_pass > 1:
            print(f"[repeat] {repo_id}/{prefix}: starting pass {n_pass} over the same files", flush=True)
        for fname in files:
            local_path = hf_hub_download(repo_id, filename=fname, repo_type="dataset")
            pf = pq.ParquetFile(local_path)
            for batch in pf.iter_batches(batch_size=512, columns=[column]):
                for val in batch.column(0).to_pylist():
                    if val and len(val) > 50:
                        yield val
            del pf
            gc.collect()
        if not loop:
            break


def _stream_domain(name: str, val_mode: bool = False) -> Iterator[str]:
    if name == "cosmopedia":
        # Use file 0 for val, files 1..5 for train (zero overlap!)
        idxs = [0] if val_mode else [1, 2, 3, 4, 5]
        return _iter_parquet_repo("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/", "text", idxs)
    elif name == "fineweb":
        idxs = [0] if val_mode else [1, 2, 3, 4, 5, 6]
        return _iter_parquet_repo("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup/", "text", idxs)
    elif name == "python":
        idxs = [0] if val_mode else [1, 2, 3]
        return _iter_parquet_repo(
            "Nan-Do/code-search-net-python", "data/", "original_string", idxs, loop=not val_mode
        )
    raise ValueError(f"Unknown domain: {name}")


def train_multidomain_tokenizer(
    output_path: Path,
    vocab_size: int = 16384,
    docs_per_domain: int = 5_000,
    seed: int = 42,
) -> Tokenizer:
    print(f"Training {vocab_size}-token BPE on {docs_per_domain*3:,} mixed docs...", flush=True)

    def batch_iter() -> Iterator[list[str]]:
        streams = {
            "cosmopedia": _stream_domain("cosmopedia", val_mode=False),
            "fineweb": _stream_domain("fineweb", val_mode=False),
            "python": _stream_domain("python", val_mode=False),
        }
        rng = random.Random(seed)
        buf: list[str] = []
        for _ in range(docs_per_domain * 3):
            r = rng.random()
            chosen = "cosmopedia" if r < 0.45 else ("fineweb" if r < 0.80 else "python")
            try:
                buf.append(next(streams[chosen]))
            except StopIteration:
                continue
            if len(buf) >= 512:
                yield buf
                buf = []
        if buf:
            yield buf

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOS_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(batch_iter(), trainer=trainer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(output_path))
    assert tok.token_to_id(EOS_TOKEN) == 0, "EOS token must be ID 0"
    print(f"Saved {vocab_size}-token multidomain tokenizer -> {output_path}", flush=True)
    return tok


def _write_tokens(
    tok: Tokenizer,
    text_iter: Iterator[str],
    out_path: Path,
    target_tokens: int,
    desc: str,
) -> int:
    eos_id = tok.token_to_id(EOS_TOKEN)
    arr = np.memmap(out_path, dtype=np.uint16, mode="w+", shape=(target_tokens,))
    pos = 0
    docs = 0
    batch: list[str] = []
    pbar = tqdm(total=target_tokens, unit="tok", unit_scale=True, desc=desc)
    while pos < target_tokens:
        try:
            batch.append(next(text_iter))
        except StopIteration:
            break
        if len(batch) < 256:
            continue
        encs = tok.encode_batch(batch)
        batch.clear()
        for enc in encs:
            ids = enc.ids + [eos_id]
            n = min(len(ids), target_tokens - pos)
            arr[pos : pos + n] = np.asarray(ids[:n], dtype=np.uint16)
            pos += n
            docs += 1
            pbar.update(n)
            if pos >= target_tokens:
                break
    arr.flush()
    del arr
    pbar.close()
    gc.collect()
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 3-domain shards for 47M DiLoCo")
    parser.add_argument("--artifacts-dir", default="data/artifacts_multidomain")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--tokens-per-shard", type=int, default=75_000_000)
    parser.add_argument("--val-tokens-per-domain", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python-frac", type=float, default=0.20,
                        help="fraction of documents drawn from Python; prose keeps the 45:35 cosmopedia:fineweb ratio")
    parser.add_argument("--tokenizer", default=None, help="reuse this tokenizer.json (copied into artifacts-dir)")
    parser.add_argument("--val-from", default=None, help="copy val_*.bin from this directory instead of rebuilding")
    args = parser.parse_args()

    out_dir = Path(args.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"

    if args.tokenizer and not tok_path.exists():
        import shutil
        shutil.copy(args.tokenizer, tok_path)
    if args.val_from:
        import shutil
        for name in ("cosmopedia", "fineweb", "python"):
            src = Path(args.val_from) / f"val_{name}.bin"
            if not (out_dir / src.name).exists():
                shutil.copy(src, out_dir / src.name)
    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        print(f"Loaded existing tokenizer from {tok_path}", flush=True)
    else:
        tok = train_multidomain_tokenizer(tok_path, vocab_size=args.vocab_size, seed=args.seed)

    # 1. Per-domain validation memmaps (skip if already built)
    for name in ("cosmopedia", "fineweb", "python"):
        vp = out_dir / f"val_{name}.bin"
        if vp.exists() and vp.stat().st_size == args.val_tokens_per_domain * 2:
            print(f"Skipping existing {vp.name}", flush=True)
            continue
        _write_tokens(tok, _stream_domain(name, val_mode=True), vp, args.val_tokens_per_domain, f"val_{name}")

    # 2. Disjoint interleaved training shards (45% cosmopedia, 35% fineweb, 20% python)
    streams = {
        "cosmopedia": _stream_domain("cosmopedia", val_mode=False),
        "fineweb": _stream_domain("fineweb", val_mode=False),
        "python": _stream_domain("python", val_mode=False),
    }
    rng = random.Random(args.seed)
    prose = 1.0 - args.python_frac
    c_cut, f_cut = prose * 0.45 / 0.80, prose  # cosmopedia : fineweb = 45 : 35 within the prose share

    def mixed_stream() -> Iterator[str]:
        while True:
            r = rng.random()
            if r < c_cut:
                yield next(streams["cosmopedia"])
            elif r < f_cut:
                yield next(streams["fineweb"])
            else:
                yield next(streams["python"])

    mixed = mixed_stream()
    shard_meta = []
    for s in range(args.num_shards):
        shard_path = out_dir / f"train_shard_{s:02d}.bin"
        docs = _write_tokens(
            tok,
            mixed,
            shard_path,
            args.tokens_per_shard,
            desc=f"train_shard_{s:02d}",
        )
        shard_meta.append({"shard": s, "path": shard_path.name, "tokens": args.tokens_per_shard, "docs": docs})

    meta = {
        "vocab_size": args.vocab_size,
        "eos_token_id": 0,
        "domains": {"cosmopedia_v2": round(c_cut, 4), "fineweb_edu": round(f_cut - c_cut, 4),
                    "python_csn": round(args.python_frac, 4)},
        "num_shards": args.num_shards,
        "tokens_per_shard": args.tokens_per_shard,
        "total_train_tokens": args.num_shards * args.tokens_per_shard,
        "val_tokens_per_domain": args.val_tokens_per_domain,
        "shards": shard_meta,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Done! Wrote {args.num_shards} shards ({meta['total_train_tokens']:,} total tokens) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
