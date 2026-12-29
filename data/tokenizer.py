"""Train a custom 10,000-token Byte-level BPE tokenizer from scratch on TinyStories v1."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

EOS_TOKEN = "<|endoftext|>"


def story_iterator(
    dataset_name: str,
    split: str,
    num_stories: int,
    seed: int = 42,
    batch_size: int = 1000,
) -> Iterator[list[str]]:
    ds = load_dataset(dataset_name, split=split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=50_000)
    batch: list[str] = []
    count = 0
    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        batch.append(text)
        count += 1
        if len(batch) >= batch_size:
            yield batch
            batch = []
        if count >= num_stories:
            break
    if batch:
        yield batch


def train_tokenizer(
    output_path: str | Path,
    dataset_name: str = "roneneldan/TinyStories",
    vocab_size: int = 10_000,
    num_stories: int = 200_000,
    seed: int = 42,
) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOS_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train_from_iterator(
        story_iterator(dataset_name, "train", num_stories=num_stories, seed=seed),
        trainer=trainer,
        length=num_stories,
    )

    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_id != 0:
        raise RuntimeError(f"Expected {EOS_TOKEN} to have ID 0, got {eos_id}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out))
    return tokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom Byte-level BPE tokenizer")
    parser.add_argument("--dataset", default="roneneldan/TinyStories")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--num-stories", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/artifacts/tokenizer.json")
    args = parser.parse_args()

    tok = train_tokenizer(
        output_path=args.output,
        dataset_name=args.dataset,
        vocab_size=args.vocab_size,
        num_stories=args.num_stories,
        seed=args.seed,
    )
    print(f"Saved tokenizer ({tok.get_vocab_size()} tokens) to {args.output}")
    sample = "Once upon a time, there was a little fox who lived in a forest."
    enc = tok.encode(sample)
    print(f"Sample ({len(enc.ids)} tokens): {enc.tokens}")


if __name__ == "__main__":
    main()
