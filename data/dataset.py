"""Fast deterministic uint16 memmap dataset loader for CPU training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class MemmapDataset:
    """Sequential, deterministic, zero-copy uint16 token stream.

    Because train.bin is already shuffled at the story level with seed=42 and we
    train for < 1 epoch, sequential non-overlapping slicing by global micro-step
    guarantees exact resumability without storing shuffled index permutations.
    """

    def __init__(self, path: str | Path, seq_len: int) -> None:
        self.path = Path(path)
        self.seq_len = seq_len
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        # Each sample uses seq_len + 1 contiguous tokens (input + target shifted by 1)
        self.num_tokens = len(self.data)
        self.num_sequences = (self.num_tokens - 1) // seq_len

    def get_batch_by_index(
        self, start_seq_idx: int, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for i in range(batch_size):
            seq_idx = (start_seq_idx + i) % self.num_sequences
            offset = seq_idx * self.seq_len
            chunk = self.data[offset : offset + self.seq_len + 1]
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        return torch.from_numpy(xs), torch.from_numpy(ys)


def get_batch(
    dataset: MemmapDataset,
    start_seq_idx: int,
    batch_size: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = dataset.get_batch_by_index(start_seq_idx, batch_size)
    if device != "cpu":
        x = x.to(device)
        y = y.to(device)
    return x, y
