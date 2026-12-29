"""Track 3 Synthetic Reasoning & Grokking Datasets.

Task 3A — Modular Addition (a + b mod p):
  Sequence: [a, PLUS, b, EQ, (a + b) % p]
  Exact train/val split over all p^2 ordered pairs (zero overlap).
  Produces classic Power et al. (2022) / Nanda et al. (2023) grokking & Fourier circuits.

Task 3B — Symbolic State Tracking (Multi-Step Assignment, Swap, Increment):
  Variables V0..V{k-1} initialized to values in [0, V_max), followed by a chain of
  ASSIGN / SWAP / INC operations and a final query `? Vi -> ans`.
  Tests compositional algorithmic state tracking in small Transformers.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass
class ModAddVocab:
    p: int = 97

    @property
    def plus_id(self) -> int:
        return self.p

    @property
    def eq_id(self) -> int:
        return self.p + 1

    @property
    def vocab_size(self) -> int:
        return self.p + 2


class ModularAdditionDataset(Dataset):
    """Exact disjoint train/val split of (a + b) mod p."""

    def __init__(
        self,
        p: int = 97,
        train_frac: float = 0.35,
        split: str = "train",
        seed: int = 42,
    ) -> None:
        self.vocab = ModAddVocab(p=p)
        pairs = [(a, b) for a in range(p) for b in range(p)]
        rng = random.Random(seed)
        rng.shuffle(pairs)
        cut = int(len(pairs) * train_frac)
        chosen = pairs[:cut] if split == "train" else pairs[cut:]
        self.inputs = torch.tensor(
            [[a, self.vocab.plus_id, b, self.vocab.eq_id] for a, b in chosen],
            dtype=torch.long,
        )
        self.targets = torch.tensor([(a + b) % p for a, b in chosen], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx]


class StateTrackingVocab:
    """Compact integer vocabulary for symbolic state-tracking chains."""

    def __init__(self, n_vars: int = 4, n_vals: int = 16) -> None:
        self.n_vars = n_vars
        self.n_vals = n_vals
        # 0..n_vals-1: integer values
        # n_vals..n_vals+n_vars-1: variable IDs V0..V{k-1}
        # special ops after that
        base = n_vals + n_vars
        self.OP_SET = base
        self.OP_SWAP = base + 1
        self.OP_INC = base + 2
        self.OP_QUERY = base + 3
        self.OP_SEP = base + 4
        self.PAD = base + 5
        self.vocab_size = base + 6

    def var_id(self, v: int) -> int:
        return self.n_vals + v


class StateTrackingDataset(Dataset):
    """Multi-step variable initialization + SWAP/SET/INC chain + final query."""

    def __init__(
        self,
        n_samples: int = 30_000,
        n_vars: int = 4,
        n_vals: int = 16,
        n_ops: int = 6,
        seed: int = 42,
    ) -> None:
        self.vocab = StateTrackingVocab(n_vars=n_vars, n_vals=n_vals)
        rng = random.Random(seed)
        seqs: list[list[int]] = []
        ans: list[int] = []

        for _ in range(n_samples):
            state = [rng.randrange(n_vals) for _ in range(n_vars)]
            toks: list[int] = []
            # Initial assignments: SET V0 val0 SEP SET V1 val1 SEP ...
            for v in range(n_vars):
                toks.extend([self.vocab.OP_SET, self.vocab.var_id(v), state[v], self.vocab.OP_SEP])
            # Random operation chain
            for _ in range(n_ops):
                op = rng.choice(("swap", "inc", "set"))
                if op == "swap":
                    u, w = rng.sample(range(n_vars), 2)
                    state[u], state[w] = state[w], state[u]
                    toks.extend([self.vocab.OP_SWAP, self.vocab.var_id(u), self.vocab.var_id(w), self.vocab.OP_SEP])
                elif op == "inc":
                    u = rng.randrange(n_vars)
                    state[u] = (state[u] + 1) % n_vals
                    toks.extend([self.vocab.OP_INC, self.vocab.var_id(u), self.vocab.PAD, self.vocab.OP_SEP])
                else:
                    u = rng.randrange(n_vars)
                    val = rng.randrange(n_vals)
                    state[u] = val
                    toks.extend([self.vocab.OP_SET, self.vocab.var_id(u), val, self.vocab.OP_SEP])
            q = rng.randrange(n_vars)
            toks.extend([self.vocab.OP_QUERY, self.vocab.var_id(q)])
            seqs.append(toks)
            ans.append(state[q])

        self.inputs = torch.tensor(seqs, dtype=torch.long)
        self.targets = torch.tensor(ans, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx]
