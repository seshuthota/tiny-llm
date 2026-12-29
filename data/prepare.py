"""Pre-tokenize TinyStories v1 into deterministic uint16 binary memmaps (train.bin, val.bin)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm

from data.tokenizer import EOS_TOKEN


def tokenize_split_to_memmap(
    tokenizer: Tokenizer,
    dataset_name: str,
    split: str,
    target_tokens: int,
    output_path: Path,
    seed: int = 42,
    batch_size: int = 1024,
) -> dict[str, int]:
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise ValueError(f"Tokenizer missing {EOS_TOKEN}")
    if tokenizer.get_vocab_size() > 65535:
        raise ValueError("Vocab size exceeds uint16 capacity")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.memmap(output_path, dtype=np.uint16, mode="w+", shape=(target_tokens,))

    ds = load_dataset(dataset_name, split=split, streaming=True)
    if split == "train":
        ds = ds.shuffle(seed=seed, buffer_size=50_000)

    written = 0
    stories = 0
    batch_texts: list[str] = []

    pbar = tqdm(total=target_tokens, unit="tok", unit_scale=True, desc=f"Tokenizing {split}")
    try:
        for row in ds:
            text = row.get("text", "")
            if not text:
                continue
            batch_texts.append(text)
            if len(batch_texts) < batch_size:
                continue

            written, stories = _flush_batch(
                tokenizer, batch_texts, eos_id, arr, written, target_tokens, stories, pbar
            )
            batch_texts = []
            if written >= target_tokens:
                break

        if batch_texts and written < target_tokens:
            written, stories = _flush_batch(
                tokenizer, batch_texts, eos_id, arr, written, target_tokens, stories, pbar
            )
    finally:
        arr.flush()
        pbar.close()

    if written < target_tokens:
        # Truncate file if split had fewer tokens than requested
        del arr
        truncated = np.memmap(output_path, dtype=np.uint16, mode="r+", shape=(written,))
        truncated.flush()

    return {"tokens": written, "stories": stories}


def _flush_batch(
    tokenizer: Tokenizer,
    batch_texts: list[str],
    eos_id: int,
    arr: np.memmap,
    written: int,
    target_tokens: int,
    stories: int,
    pbar: tqdm,
) -> tuple[int, int]:
    encodings = tokenizer.encode_batch(batch_texts)
    chunk: list[int] = []
    for enc in encodings:
        chunk.extend(enc.ids)
        chunk.append(eos_id)
        stories += 1
        if written + len(chunk) >= target_tokens:
            break

    remaining = target_tokens - written
    take = min(len(chunk), remaining)
    if take > 0:
        arr[written : written + take] = np.asarray(chunk[:take], dtype=np.uint16)
        written += take
        pbar.update(take)
    return written, stories


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare uint16 memmap datasets")
    parser.add_argument("--dataset", default="roneneldan/TinyStories")
    parser.add_argument("--tokenizer", default="data/artifacts/tokenizer.json")
    parser.add_argument("--artifacts-dir", default="data/artifacts")
    parser.add_argument("--train-tokens", type=int, default=100_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    artifacts = Path(args.artifacts_dir)

    train_stats = tokenize_split_to_memmap(
        tok, args.dataset, "train", args.train_tokens, artifacts / "train.bin", seed=args.seed
    )
    val_stats = tokenize_split_to_memmap(
        tok, args.dataset, "validation", args.val_tokens, artifacts / "val.bin", seed=args.seed
    )

    meta = {
        "dataset": args.dataset,
        "vocab_size": tok.get_vocab_size(),
        "eos_token_id": tok.token_to_id(EOS_TOKEN),
        "seed": args.seed,
        "train": train_stats,
        "val": val_stats,
    }
    meta_path = artifacts / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Prepared datasets. Metadata saved to {meta_path}:\n{json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()
