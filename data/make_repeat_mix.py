"""CIRCUIT_DYNAMICS_PLAN E3 step 2: prose-only streams with extra within-context repetition.

Takes the 0%-Python stream (data/artifacts_local_py0) and, in a fraction `--p` of the trainer's 256-token rows that
contain no document boundary, copies a span of the row's own text to a later position in the same row:
  L ~ U[16, 64], source start a ~ U[0, 128 - L], destination start b ~ U[a + L, 256 - L]; row[b:b+L] = row[a:a+L].
Everything else (documents, order, token counts, val sets, tokenizer) is unchanged, so the arms differ only in how
many tokens a copying head can predict. The choice is deterministic per row index (seeded rng).

usage: python data/make_repeat_mix.py --p 0.2 --out data/artifacts_rep_p020 [--tokens 92e6]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
T, EOS = 256, 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=REPO / "data/artifacts_local_py0")
    ap.add_argument("--tokens", type=float, default=92e6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    meta = json.loads((args.src / "meta.json").read_text())
    n = int(args.tokens) // T * T + 1
    parts, need = [], n
    for s in meta["shards"]:
        a = np.memmap(args.src / s["path"], dtype=np.uint16, mode="r")
        parts.append(np.asarray(a[:need]))
        need -= len(parts[-1])
        if need <= 0:
            break
    x = np.concatenate(parts).copy()
    rng = np.random.default_rng(args.seed)
    n_rows = (len(x) - 1) // T
    pick = rng.random(n_rows) < args.p
    L = rng.integers(16, 65, n_rows)
    u1, u2 = rng.random(n_rows), rng.random(n_rows)
    n_mod = 0
    for r in np.flatnonzero(pick):
        row = x[r * T:(r + 1) * T]  # view
        if (row == EOS).any():
            continue
        l = int(L[r])
        a = int(u1[r] * (128 - l + 1))
        b = a + l + int(u2[r] * (T - l - (a + l) + 1))
        row[b:b + l] = row[a:a + l].copy()
        n_mod += 1
    args.out.mkdir(parents=True, exist_ok=True)
    x.tofile(args.out / "train_shard_00.bin")
    for f in ["tokenizer.json", "val_cosmopedia.bin", "val_fineweb.bin", "val_python.bin"]:
        dst = args.out / f
        if not dst.exists():
            os.symlink((args.src / f).resolve(), dst)
    out_meta = {k: v for k, v in meta.items() if k != "shards"}
    out_meta.update({"shards": [{"shard": 0, "path": "train_shard_00.bin", "tokens": int(len(x))}],
                     "repeat_mix": {"p": args.p, "rows": int(n_rows), "rows_modified": n_mod,
                                    "frac_rows_modified": n_mod / n_rows, "src": str(args.src)}})
    (args.out / "meta.json").write_text(json.dumps(out_meta, indent=1))
    print(json.dumps(out_meta["repeat_mix"]))


if __name__ == "__main__":
    main()
