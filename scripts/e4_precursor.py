"""CIRCUIT_DYNAMICS_PLAN E4: does the layer-0 precursor predict the state-tracking escape?

For each seed's dense checkpoints (run_track3_fresh_data.py --save-every 250) measure, on the run's own val set:
  attn0  = layer-0 attention from the query position to tokens naming the queried variable (best head),
           the same quantity as hidden_progress_analysis.py's attn_to_query_var["0"];
  d0_acc = accuracy on dependency-depth-0 questions.
Preregistered: precursor step = first ckpt with attn0 >= 0.10; escape step = first ckpt with d0_acc >= 0.50.
A precursor "precedes" only if strictly earlier.

usage: PYTHONPATH=. .venv-gpu/bin/python scripts/e4_precursor.py --seeds 44 45 ... [--out results_track3/e4/precursor.json]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import numpy as np

from data.synthetic_tasks import StateTrackingDataset
from scripts.hidden_progress_analysis import N_OPS, N_VALS, N_VARS, load_model, run_cache
from scripts.run_track3_depth_sweep import dependency_depths

ATTN_THR, D0_THR = 0.10, 0.50
CKPT_FMT = "checkpoints_track3/e4_s{seed}"


def spearman(a, b) -> float:
    ra, rb = (np.argsort(np.argsort(v, kind="stable")).astype(float) for v in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1])  # no tie correction; ties are unlikely at 250-step resolution


def analyze(seed: int, dev) -> dict:
    ckdir = Path(CKPT_FMT.format(seed=seed))
    mcfg = json.loads((ckdir / "model_config.json").read_text())
    ckpts = sorted(ckdir.glob("step_*.safetensors"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
    val = StateTrackingDataset(n_samples=4000, n_vars=N_VARS, n_vals=N_VALS, n_ops=N_OPS, seed=seed + 10_000)
    d0 = torch.tensor(dependency_depths(val, N_VARS)) == 0
    qt = (val.inputs == val.inputs[:, -1:]).float()
    qt[:, -1] = 0
    rows = []
    for p in ckpts:
        m = load_model(p, mcfg, dev)
        logits, _, attn = run_cache(m, val.inputs, dev)
        pred = logits.argmax(-1).cpu()
        a0 = attn["attn_pattern.0"]  # (B, H, T) from the query position
        rows.append({"step": int(re.findall(r"\d+", p.name)[0]),
                     "attn0": round(float((a0 * qt.unsqueeze(1)).sum(-1).mean(0).max()), 4),
                     "d0_acc": round(float((pred == val.targets)[d0].float().mean()), 4),
                     "val_acc": round(float((pred == val.targets).float().mean()), 4)})
    first = lambda key, thr: next((r["step"] for r in rows if r[key] >= thr), None)
    pre, esc = first("attn0", ATTN_THR), first("d0_acc", D0_THR)
    return {"seed": seed, "precursor_step": pre, "escape_step": esc,
            "lead": (esc - pre) if pre is not None and esc is not None else None, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("results_track3/e4/precursor.json"))
    ap.add_argument("--ckpt-fmt", default=CKPT_FMT)
    args = ap.parse_args()
    globals()["CKPT_FMT"] = args.ckpt_fmt
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    runs = [analyze(s, dev) for s in args.seeds]
    for r in runs:
        print(f"seed {r['seed']}: precursor {r['precursor_step']} escape {r['escape_step']} lead {r['lead']}", flush=True)
    both = [r for r in runs if r["precursor_step"] is not None and r["escape_step"] is not None]
    n_lead = sum(r["lead"] > 0 for r in both)
    rho = spearman([r["precursor_step"] for r in both], [r["escape_step"] for r in both]) if len(both) >= 3 else None
    summ = {"n_seeds": len(runs), "n_with_both": len(both), "n_precursor_strictly_first": n_lead,
            "spearman_precursor_vs_escape": rho,
            "verdict": ("replicated" if n_lead >= 7 and rho is not None and rho >= 0.7 else
                        "failed" if n_lead < 6 or rho is None or rho < 0.4 else "partial")}
    print(json.dumps(summ, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summ, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
