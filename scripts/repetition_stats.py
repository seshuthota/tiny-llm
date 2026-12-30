"""CIRCUIT_DYNAMICS_PLAN E3 step 1: within-context repetition statistics of the training data.

Text is cut into the trainer's 256-token windows; a token can only look back within its own window and its own
document (the trainer masks attention across EOS). For each position t (predicting x[t+1]):
  key1_seen   : x[t] occurred earlier in the context
  ind1_hit    : ... and the token after its most recent earlier occurrence equals x[t+1]
                ("induction-predictable": what a 1-token-key induction head would predict correctly)
  key2_seen / ind2_hit : the same with the bigram (x[t-1], x[t]) as key
  dist2       : distance back to the most recent earlier bigram match, for ind2 hits
Rates are fractions of all scored positions.

usage: python scripts/repetition_stats.py [--out results/e3/repetition_stats.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
T, EOS = 256, 0


def window_stats(arr: np.ndarray, max_tokens: int) -> dict:
    n_win = min(len(arr), max_tokens) // T
    c = dict(pos=0, key1=0, ind1=0, key2=0, ind2=0)
    dists = []
    for w in range(n_win):
        x = arr[w * T:(w + 1) * T].tolist()
        last1: dict = {}
        last2: dict = {}
        for t in range(T - 1):
            if x[t] == EOS:  # new document: forget context
                last1.clear(); last2.clear()
                continue
            nxt = x[t + 1]
            if nxt == EOS:
                continue
            c["pos"] += 1
            k1 = x[t]
            if k1 in last1:
                c["key1"] += 1
                c["ind1"] += x[last1[k1] + 1] == nxt
            if t > 0 and x[t - 1] != EOS:
                k2 = (x[t - 1], x[t])
                if k2 in last2:
                    c["key2"] += 1
                    if x[last2[k2] + 1] == nxt:
                        c["ind2"] += 1
                        dists.append(t - last2[k2])
                last2[k2] = t
            last1[k1] = t
    p = max(1, c["pos"])
    d = np.array(dists) if dists else np.array([0])
    return {"positions": c["pos"],
            "key1_seen": c["key1"] / p, "ind1_hit": c["ind1"] / p,
            "key2_seen": c["key2"] / p, "ind2_hit": c["ind2"] / p,
            "ind2_dist_median": float(np.median(d)), "ind2_dist_p90": float(np.percentile(d, 90))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/e3/repetition_stats.json")
    ap.add_argument("--train-tokens", type=int, default=8_000_000)
    ap.add_argument("--extra-dirs", type=Path, nargs="*", default=[], help="also measure these streams' first shard")
    args = ap.parse_args()
    res = {"by_domain_val": {}, "train_mix_first_tokens": {}}
    d20 = REPO / "data/artifacts_local_py20"
    for dom in ["cosmopedia", "fineweb", "python"]:
        arr = np.memmap(d20 / f"val_{dom}.bin", dtype=np.uint16, mode="r")
        res["by_domain_val"][dom] = window_stats(arr, len(arr))
        print(dom, res["by_domain_val"][dom], flush=True)
    for mix in ["py20", "py0"]:
        arr = np.memmap(REPO / f"data/artifacts_local_{mix}/train_shard_00.bin", dtype=np.uint16, mode="r")
        res["train_mix_first_tokens"][mix] = window_stats(arr, args.train_tokens)
        print(mix, res["train_mix_first_tokens"][mix], flush=True)
    for d in args.extra_dirs:
        arr = np.memmap(d / "train_shard_00.bin", dtype=np.uint16, mode="r")
        res["train_mix_first_tokens"][d.name] = window_stats(arr, args.train_tokens)
        print(d.name, res["train_mix_first_tokens"][d.name], flush=True)
    a, b = res["train_mix_first_tokens"]["py20"], res["train_mix_first_tokens"]["py0"]
    res["py20_over_py0"] = {k: a[k] / b[k] for k in ["ind1_hit", "ind2_hit", "key2_seen"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["py20_over_py0"], indent=1))


if __name__ == "__main__":
    main()
