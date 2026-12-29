"""Track 3 / Workstream 1.1: state-tracking depth-vs-hops sweep.

Grid (base config: configs/track3_state_tracking.yaml):
  * n_layer = 4, n_ops in {2, 3, 4, 6}
  * n_ops = 6,  n_layer in {2, 4, 6, 8}
  * control: n_layer = 4, n_ops = 6 trained 3x longer (undertraining vs depth limit)
each over several seeds.

Beyond overall val accuracy, every run is broken down by the *dependency depth* of each
validation example: the number of operations on the backward trace from the queried variable
(SWAP re-targets the trace, INC adds a hop, SET terminates it). Depth 0 means the answer is the
variable's initial value, untouched by any op. This separates "can copy a literal" from
"can compose k serial updates", which overall accuracy hides.

Usage:
  PYTHONPATH=. .venv-gpu/bin/python scripts/run_track3_depth_sweep.py --device cuda
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from data.synthetic_tasks import StateTrackingDataset
from model.config import ModelConfig
from model.transformer import TinyLM
from training.train_synthetic import run_synthetic_training

BASE_CFG = Path("configs/track3_state_tracking.yaml")
OUT_JSON = Path("results_track3/depth_sweep.json")
RUN_ROOT_RESULTS = Path("results_track3/depth_sweep")
RUN_ROOT_CKPT = Path("checkpoints_track3/depth_sweep")


def dependency_depths(ds: StateTrackingDataset, n_vars: int) -> list[int]:
    """Backward-trace dependency depth for each example (see module docstring)."""
    v = ds.vocab
    depths = []
    for row in ds.inputs.tolist():
        ops = row[4 * n_vars : -2]
        q = row[-1] - v.n_vals
        groups = [ops[i : i + 4] for i in range(0, len(ops), 4)]
        d = 0
        for op, a, b, _sep in reversed(groups):
            a_var = a - v.n_vals
            if op == v.OP_SET and a_var == q:
                d += 1
                break
            if op == v.OP_INC and a_var == q:
                d += 1
            elif op == v.OP_SWAP:
                b_var = b - v.n_vals
                if a_var == q:
                    q, d = b_var, d + 1
                elif b_var == q:
                    q, d = a_var, d + 1
        depths.append(d)
    return depths


@torch.no_grad()
def breakdown(model: TinyLM, ds: StateTrackingDataset, depths: list[int], device) -> dict:
    model.eval()
    preds = []
    for i in range(0, len(ds), 1024):
        logits, _ = model(ds.inputs[i : i + 1024].to(device))
        preds.append(logits[:, -1].argmax(-1).cpu())
    correct = (torch.cat(preds) == ds.targets).tolist()
    by = defaultdict(lambda: [0, 0])
    for d, c in zip(depths, correct):
        by[d][0] += int(c)
        by[d][1] += 1
    return {str(d): {"acc": round(by[d][0] / by[d][1], 4), "n": by[d][1]} for d in sorted(by)}


def run_one(base: dict, n_layer: int, n_ops: int, steps: int, seed: int, device: str) -> dict:
    cfg = copy.deepcopy(base)
    tag = f"L{n_layer}_ops{n_ops}_steps{steps}_s{seed}"
    cfg["experiment"]["seed"] = seed
    cfg["task"]["n_ops"] = n_ops
    cfg["model"]["n_layer"] = n_layer
    cfg["model"]["seq_len"] = max(int(cfg["model"]["seq_len"]), 4 * cfg["task"]["n_vars"] + 4 * n_ops + 2)
    cfg["training"]["total_steps"] = steps
    cfg["training"]["save_steps"] = []
    cfg["training"]["results_dir"] = str(RUN_ROOT_RESULTS / tag)
    cfg["training"]["checkpoints_dir"] = str(RUN_ROOT_CKPT / tag)
    t0 = time.time()
    last = run_synthetic_training(cfg, device_arg=device)

    # Rebuild val set exactly as the trainer did, then reload the final weights.
    t = cfg["task"]
    val_ds = StateTrackingDataset(n_samples=int(t["val_samples"]), n_vars=int(t["n_vars"]),
                                  n_vals=int(t["n_vals"]), n_ops=n_ops, seed=seed + 10_000)
    mcfg = dict(cfg["model"], vocab_size=val_ds.vocab.vocab_size)
    model = TinyLM(ModelConfig.from_dict(mcfg))
    sd = load_file(str(RUN_ROOT_CKPT / tag / f"step_{steps:06d}.safetensors"))
    if "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    model.load_state_dict(sd)
    dev = torch.device("cuda" if device in ("cuda", "auto") and torch.cuda.is_available() else "cpu")
    model.to(dev)
    by_depth = breakdown(model, val_ds, dependency_depths(val_ds, int(t["n_vars"])), dev)

    hist = [json.loads(l) for l in (RUN_ROOT_RESULTS / tag / "metrics.jsonl").read_text().splitlines()]
    best = max(hist, key=lambda r: r["val_acc"])
    rec = {"tag": tag, "n_layer": n_layer, "n_ops": n_ops, "steps": steps, "seed": seed,
           "final": last, "best_val_acc": best["val_acc"], "best_val_step": best["step"],
           "val_acc_by_dependency_depth": by_depth, "wall_s": round(time.time() - t0, 1)}
    print(f"[sweep] {tag}: final tr={last['train_acc']:.3f} va={last['val_acc']:.3f} "
          f"(best va {best['val_acc']:.3f} @ {best['step']}) | by depth "
          + " ".join(f"d{d}={v['acc']:.2f}(n={v['n']})" for d, v in by_depth.items()), flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=4000, help="matches the original Track 3B run")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--long-mult", type=int, default=3)
    args = ap.parse_args()

    base = yaml.safe_load(BASE_CFG.read_text())
    grid = sorted({(4, o) for o in (2, 3, 4, 6)} | {(l, 6) for l in (2, 4, 6, 8)})
    jobs = [(l, o, args.steps, s) for (l, o) in grid for s in args.seeds]
    jobs += [(4, 6, args.steps * args.long_mult, s) for s in args.seeds]

    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"runs": []}
    done = {r["tag"] for r in results["runs"]}
    for (l, o, st, s) in jobs:
        tag = f"L{l}_ops{o}_steps{st}_s{s}"
        if tag in done:
            print(f"[sweep] skip {tag} (done)")
            continue
        results["runs"].append(run_one(base, l, o, st, s, args.device))
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=1))
    print(f"[sweep] wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
