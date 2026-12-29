"""Random-token copying measured by LOSS (with a fresh-segment control), for every Track 1 model and Track 2.

Top-1 copy accuracy can be ~0 while the model still raises the probability of the repeated token. This scores
the second copy of a random segment against a control in which the second segment is new random tokens after
the same prefix: copy_gain = loss(new) - loss(repeat). Also reports top-1/top-5 accuracy and median rank.
Two token distributions: uniform token ids, and ids drawn from the model's own real-text unigram distribution.

Usage: PYTHONPATH=. .venv-gpu/bin/python scripts/random_copy_all_models.py --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.config import ModelConfig  # noqa: E402
from scripts.eval_track2 import list_track2_checkpoints, load_model  # noqa: E402
from scripts.followup_copying import RUNS  # noqa: E402
from scripts.track2_followups import repeat_probe, rnd  # noqa: E402

SEG_LENS = (16, 32, 64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=REPO / "results/followups/random_copy_by_loss.json")
    args = ap.parse_args()
    device = torch.device(args.device)

    tok = Tokenizer.from_file(str(REPO / "data/artifacts/tokenizer.json"))
    stories = json.loads((REPO / "results/followups/tinystories_val_200.json").read_text())
    ts_pool = torch.tensor([i for s in stories for i in tok.encode(s, add_special_tokens=False).ids], dtype=torch.long)

    t2_dir = REPO / "runs/tinylm-25m-diloco"
    t2_data = t2_dir / "data/artifacts_multidomain"
    t2_pool = torch.cat([torch.from_numpy(np.asarray(np.memmap(t2_data / f, dtype=np.uint16, mode="r")[:200_000], dtype=np.int64))
                         for f in ("val_cosmopedia.bin", "val_fineweb.bin", "val_python.bin")])

    jobs = []
    for name, cfg_rel, dev in RUNS:
        cks = sorted((REPO / dev).glob("tokens_*.safetensors"))
        if cks:
            jobs.append((name, REPO / cfg_rel, cks[-1], ts_pool))
    t2c = list_track2_checkpoints(t2_dir)
    if t2c:
        jobs.append(("t2-24m-diloco", REPO / "configs/tinylm_25m_diloco.yaml", t2c[-1], t2_pool))

    out = {}
    for name, cfg_path, ck, pool in jobs:
        cfg = ModelConfig.from_dict(yaml.safe_load(cfg_path.read_text())["model"])
        m = load_model(cfg, ck, device)
        rows = []
        for dist in ("uniform", "unigram"):
            for S in SEG_LENS:
                r = repeat_probe(m, device, S, n_rep=2, dist=dist, unigram=pool, want_grid=True)
                rows.append(r)
                print(f"{name:16s} {dist:7s} S={S:3d} loss new/rep={r['loss_last_fresh']:.2f}/{r['loss_last']:.2f} "
                      f"copy_gain={r['copy_gain']:+.3f} acc={r['acc_last']:.3f}/{r['acc_last_fresh']:.3f} "
                      f"top5={r['top5_last']:.3f}/{r['top5_last_fresh']:.3f} rank={r['median_rank_last']:.0f}/{r['median_rank_last_fresh']:.0f} "
                      f"ind={r['max_induction']:.3f}({r['top_induction_head']})", flush=True)
        out[name] = {"checkpoint": ck.name, "vocab_size": cfg.vocab_size, "rows": rows}
        del m
        torch.cuda.empty_cache()
    args.out.write_text(json.dumps(rnd(out), indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
