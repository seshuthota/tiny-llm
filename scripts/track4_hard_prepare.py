"""EXTENSION_PLAN Exp D.2 (local, $0): neuron contexts for hard-distractor auto-interpretability.

160 MLP neurons of the Track 2 model (final checkpoint), 16 per layer L0-L9:
  5 most Python-preferring (highest Cohen's d), 5 most prose-preferring (lowest d),
  3 high-variance "shared" neurons (|d| < 0.3, highest activation variance), 3 random neurons (baseline).

Splits of the per-domain val files (same as track4_prepare.py): A = seqs 0..63 (Cohen's d, variance),
B = seqs 64..95 (explain contexts, top 15), C = seqs 128..159 (held-out detection).

For each neuron, three held-out detection sets (each 5 top-activating split-C contexts + 5 distractors, shuffled):
  * random     - 5 random split-C positions (the lenient Track 4 setting);
  * same_domain - 5 positions from the same domain as most of the top contexts, activation < 10% of the
                  5th-highest held-out activation;
  * same_token - 5 positions whose token is one of the top contexts' marked tokens but whose activation is
                  < 20% of the 5th-highest held-out activation (filled from same_domain if too few).
Every context records (domain, seq, pos) so D.3 can ablate on exactly these positions.

Usage: PYTHONPATH=. .venv-gpu/bin/python scripts/track4_hard_prepare.py --device cuda
Output: results/track4/hard/neuron_contexts_hard.json
"""
from __future__ import annotations

import argparse
import json
import random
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

DOMS = {"cosmopedia": "val_cosmopedia.bin", "fineweb": "val_fineweb.bin", "python": "val_python.bin"}
N_SEQ_BC = 32


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=REPO / "results/track4/hard/neuron_contexts_hard.json")
    ap.add_argument("--ctx", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    dev = torch.device(args.device)
    run = REPO / "runs/tinylm-25m-diloco"
    data = run / "data/artifacts_multidomain"
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    cfg = ModelConfig.from_dict(yaml.safe_load((REPO / "configs/tinylm_25m_diloco.yaml").read_text())["model"])
    ckpt = list_track2_checkpoints(run)[-1]
    m = load_model(cfg, ckpt, dev)
    T, L, F_ = cfg.seq_len, cfg.n_layer, cfg.d_ff

    def seqs(fname, start, n):
        arr = np.memmap(data / fname, dtype=np.uint16, mode="r")
        return torch.from_numpy(np.stack([np.asarray(arr[(start + i) * T:(start + i + 1) * T], dtype=np.int64)
                                          for i in range(n)]))

    def acts(x):
        out = []
        for i in range(0, len(x), 16):
            cache: dict = {}
            m(x[i:i + 16].to(dev), cache=cache)
            out.append(torch.stack([cache[f"mlp_post.{l}"].half().cpu() for l in range(L)], 0))
        return torch.cat(out, 1)  # (L, B, T, F) fp16

    # split A: Cohen's d (python vs prose) and variance
    A = {d: seqs(f, 0, 64) for d, f in DOMS.items()}
    code = acts(A["python"]).float()
    mc, vc = code.mean((1, 2)), code.var((1, 2))
    del code
    prose = acts(torch.cat([A["cosmopedia"], A["fineweb"]])).float()
    mp, vp = prose.mean((1, 2)), prose.var((1, 2))
    del prose
    d = (mc - mp) / torch.sqrt(0.5 * (vc + vp) + 1e-8)  # (L, F)
    var_all = 0.5 * (vc + vp)

    rng = random.Random(args.seed)
    chosen = []
    for l in range(L):
        o = d[l].argsort(descending=True).tolist()
        py, pr = o[:5], o[::-1][:5]
        taken = set(py + pr)
        shared = [j for j in var_all[l].argsort(descending=True).tolist() if abs(float(d[l, j])) < 0.3 and j not in taken][:3]
        taken |= set(shared)
        rnd = rng.sample([j for j in range(F_) if j not in taken], 3)
        for kind, js in (("python", py), ("prose", pr), ("shared", shared), ("random", rnd)):
            chosen += [(l, j, kind) for j in js]

    Bx = torch.cat([seqs(f, 64, N_SEQ_BC) for f in DOMS.values()])
    Cx = torch.cat([seqs(f, 128, N_SEQ_BC) for f in DOMS.values()])
    dom_of = [dm for dm in DOMS for _ in range(N_SEQ_BC)]
    Ba, Ca = acts(Bx), acts(Cx)

    def snippet(x, b, t, v):
        lo, hi = max(0, t - args.ctx), min(T, t + 4)
        text = f"{tok.decode(x[b, lo:t].tolist())}[[{tok.decode([int(x[b, t])])}]]{tok.decode(x[b, t + 1:hi].tolist())}"
        return {"text": text, "activation": round(float(v), 3), "domain": dom_of[b], "seq": b, "pos": t,
                "token_id": int(x[b, t])}

    def top_positions(v, k, used):
        res = []
        for f in v.flatten().argsort(descending=True).tolist():
            b, t = divmod(f, v.shape[1])
            if t < 4 or (b, t // 8) in used:
                continue
            used.add((b, t // 8))
            res.append((b, t))
            if len(res) == k:
                break
        return res

    def pick(cands, k, used):
        rng.shuffle(cands)
        res = []
        for b, t in cands:
            if t < 4 or (b, t // 8) in used:
                continue
            used.add((b, t // 8))
            res.append((b, t))
            if len(res) == k:
                break
        return res

    out = []
    for n_i, (l, j, kind) in enumerate(chosen):
        vb, vc_ = Ba[l, :, :, j].float(), Ca[l, :, :, j].float()
        explain = [snippet(Bx, b, t, vb[b, t]) for b, t in top_positions(vb, 15, set())]
        used: set = set()
        top = top_positions(vc_, 5, used)
        thr = float(vc_[top[-1]]) if top else 0.0
        top_s = [snippet(Cx, b, t, vc_[b, t]) for b, t in top]
        doms = [s["domain"] for s in top_s]
        main_dom = max(set(doms), key=doms.count)
        dom_rows = [b for b in range(len(Cx)) if dom_of[b] == main_dom]
        low = (vc_.abs() < 0.1 * abs(thr))
        same_dom = [(b, t) for b in dom_rows for t in torch.nonzero(low[b]).flatten().tolist()]
        toks = {s["token_id"] for s in top_s}
        tok_mask = torch.zeros_like(low)
        for ti in toks:
            tok_mask |= (Cx == ti)
        same_tok = [tuple(p) for p in torch.nonzero(tok_mask & (vc_ < 0.2 * thr)).tolist()]
        rand_c = [(b, t) for b, t in ((rng.randrange(len(Cx)), rng.randrange(4, T)) for _ in range(200))]

        sets = {}
        for name, cands in (("random", rand_c), ("same_domain", same_dom), ("same_token", same_tok)):
            u = set(used)
            dist = pick(list(cands), 5, u)
            n_fill = 0
            if len(dist) < 5:  # same_token may run short: fill from same-domain inactive positions
                extra = pick(list(same_dom), 5 - len(dist), u)
                n_fill = len(extra)
                dist += extra
            items = [dict(s, label=1) for s in top_s] + [dict(snippet(Cx, b, t, vc_[b, t]), label=0) for b, t in dist]
            rng.shuffle(items)
            sets[name] = {"items": items, "n_filled_from_same_domain": n_fill}
        out.append({"id": f"L{l}N{j}", "layer": l, "neuron": j, "kind": kind, "cohens_d": round(float(d[l, j]), 3),
                    "main_domain": main_dom, "threshold_act": round(thr, 3), "explain_contexts": explain,
                    "holdout": sets})
        if n_i % 16 == 15:
            print(f"layer {l} done", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"checkpoint": str(ckpt.name), "neurons": out}, indent=1))
    short = sum(n["holdout"]["same_token"]["n_filled_from_same_domain"] > 0 for n in out)
    print(f"wrote {len(out)} neurons -> {args.out}; same_token sets needing fill: {short}", flush=True)


if __name__ == "__main__":
    main()
