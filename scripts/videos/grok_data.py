"""Collect the numbers shown in explainer video 4 (grokking mod-97 addition).

    .venv-gpu/bin/python scripts/videos/grok_data.py

Reads results_track3/grokking_mod97/metrics.jsonl, results_track3/fourier_ablation.json,
configs/track3_grokking_mod97.yaml and the number embeddings of the checkpoints in
checkpoints_track3/grokking_mod97/ (REPORT.md §3.2). Writes scripts/videos/data/grok.json.

The "clock" picture: for frequency k, each number a's embedding E_a is projected onto
u_k = sum_a cos(2*pi*k*a/p) E_a and v_k = sum_a sin(2*pi*k*a/p) E_a (normalised).
If the model stores a as an angle 2*pi*k*a/p, the 97 points lie on a circle.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import yaml
from safetensors.numpy import load_file

REPO = Path(__file__).resolve().parents[2]
CK = REPO / "checkpoints_track3/grokking_mod97"
OUT = REPO / "scripts/videos/data/grok.json"


def main() -> None:
    cfg = yaml.safe_load((REPO / "configs/track3_grokking_mod97.yaml").read_text())
    p = cfg["task"]["p"]
    metrics = [json.loads(l) for l in open(REPO / "results_track3/grokking_mod97/metrics.jsonl") if l.strip()]
    four = json.load(open(REPO / "results_track3/fourier_ablation.json"))
    k_main = four["top5_freqs"][0]
    a = np.arange(p)
    circles = []
    for f in sorted(CK.glob("step_*.safetensors")):
        step = int(re.search(r"step_(\d+)", f.name).group(1))
        sd = load_file(str(f))
        key = next(k for k in sd if k.endswith("tok_emb.weight"))
        E = sd[key][:p].astype(np.float64)
        E = E - E.mean(0)
        u = (np.cos(2 * np.pi * k_main * a / p)[:, None] * E).sum(0)
        v = (np.sin(2 * np.pi * k_main * a / p)[:, None] * E).sum(0)
        x = E @ (u / np.linalg.norm(u)); y = E @ (v / np.linalg.norm(v))
        # share of the embedding's variance captured by this 2-D plane
        share = float((x ** 2 + y ** 2).sum() / (E ** 2).sum())
        circles.append({"step": step, "x": x.round(4).tolist(), "y": y.round(4).tolist(), "plane_share": round(share, 4)})
        print(step, "variance in the k=%d plane: %.3f" % (k_main, share))
    n_pairs = p * p
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        "p": p, "train_frac": cfg["task"]["train_frac"], "n_pairs": n_pairs,
        "n_train": round(n_pairs * cfg["task"]["train_frac"]),
        "model": {k: cfg["model"][k] for k in ("n_layer", "d_model", "n_head")},
        "weight_decay": cfg["training"]["weight_decay"],
        "metrics": [{k: m[k] for k in ("step", "train_acc", "val_acc", "fourier_top5_frac")} for m in metrics],
        "spectrum_trajectory": four["trajectory"], "final_spectrum": four["final_spectrum"],
        "top5_freqs": four["top5_freqs"], "key_freqs_80pct": four["key_freqs_80pct"],
        "k_main": k_main, "circles": circles,
        "ablation": four["ablations"],
    }, open(OUT, "w"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
