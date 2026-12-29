"""Track 4 local preparation ($0, local GPU): everything the LLM judge / auto-interp step needs.

1. Stories: 50 fixed TinyStories-style prompts -> one completion each from the 7 Track 1 final models plus
   baseline-9m developmental checkpoints (4M / 12M / 50M tokens). Saved blinded (random ids, shuffled) with a
   separate key file.
2. Neurons: top-20 Python-specialist and top-20 prose-specialist MLP neurons of the Track 2 model (Cohen's d,
   same definition as eval_track2.py). For each: top-activating contexts on an "explain" split, plus a held-out
   detection set (5 top-activating + 5 random contexts, shuffled) used to score the LLM's explanation.

Usage: PYTHONPATH=. .venv-gpu/bin/python scripts/track4_prepare.py --device cuda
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
import torch.nn.functional as F  # noqa: E402
from scripts.eval_track2 import list_track2_checkpoints, load_model  # noqa: E402


@torch.no_grad()
def generate_story(model, tok, prompt, device, max_new_tokens=150, temperature=0.8, top_p=0.9, seed=42):
    """Nucleus sampling that stops at the end-of-text token (TinyStories documents are EOS-separated)."""
    g = torch.Generator(device=device).manual_seed(seed)
    eos = int(model.config.eos_token_id)
    x = torch.tensor([[eos] + tok.encode(prompt).ids], dtype=torch.long, device=device)  # start-of-document context
    n0 = x.shape[1]
    for _ in range(max_new_tokens):
        logits, _ = model(x[:, -model.config.seq_len:])
        probs = F.softmax(logits[0, -1].float() / temperature, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        sp[(torch.cumsum(sp, -1) - sp) > top_p] = 0.0
        nxt = si[torch.multinomial(sp / sp.sum(), 1, generator=g)]
        if int(nxt) == eos:
            break
        x = torch.cat([x, nxt.view(1, 1)], 1)
    return tok.decode(x[0, 1:].tolist()), int(x.shape[1] - n0)

PROMPTS = [
    "Once upon a time, there was a little girl named Lily. She loved to",
    "Tom had a red ball. One day, he went to the park and",
    "There was a small dog who lived in a big house. Every morning, the dog",
    "Mia and her brother Ben wanted to build a sandcastle. They",
    "One day, a little bird fell out of its nest. A kind boy",
    "Sara found a shiny key under her bed. She wondered",
    "The sun was hot, so Max went to the lake. When he got there,",
    "Once upon a time, a cat and a mouse were friends. One day,",
    "Lucy was sad because her toy was broken. Her mom said,",
    "In a little town, there was a baker who made the best cakes. One morning,",
    "Tim wanted to climb the big tree. His dad told him",
    "A little fish swam in the blue sea. It saw a",
    "Anna had a garden with many flowers. One day, she saw that",
    "The children were playing in the snow. Suddenly,",
    "Ben was scared of the dark. One night, he heard a noise and",
    "Once upon a time, there was a big, friendly bear. The bear liked to",
    "Lily and her friend Zoe went to the beach. They found",
    "A boy named Sam had a new bike. He was so happy that",
    "The old man had a magic hat. When he put it on,",
    "Kitty the cat wanted to catch a butterfly. She",
    "It was Jack's birthday. His mom gave him a box, and inside was",
    "One rainy day, Emma could not go outside. So she",
    "There was a little car that could talk. It said to the big truck,",
    "Max and his dog went for a walk in the forest. They saw",
    "Once upon a time, a princess lived in a tall castle. She was lonely because",
    "Tom liked to help his grandma. One day, she asked him to",
    "A small frog sat on a lily pad. It wanted to",
    "The teacher gave everyone a crayon. Lily drew a",
    "Ben's ice cream fell on the ground. He started to cry, but then",
    "A little star in the sky was very bright. One night,",
    "Sue had a doll named Rosy. Every night, Sue",
    "The farmer had a cow, a pig and a hen. One morning, the hen",
    "Once upon a time, a boy found a big egg in the grass. He",
    "Mom baked cookies and put them on the table. When she came back,",
    "Lily wanted to be a doctor. She took her teddy bear and",
    "The wind blew the kite high into the sky. Then",
    "A kind girl named Amy saw an old lady carrying heavy bags. Amy",
    "Two friends, a duck and a rabbit, wanted to cross the river. The duck said,",
    "Tim lost his favorite blue sock. He looked everywhere, and finally",
    "Once upon a time, there was a tiny mouse who was very brave. One day,",
    "The family went on a trip to the mountains. On the way,",
    "Jill had a jar of honey. A hungry bear came and",
    "One day, Sam's teacher said there would be a surprise. Sam",
    "There was a robot who wanted to dance. Every day, the robot",
    "Lucy saw a puppy in the rain. It was cold and wet, so",
    "The king had a golden crown. One day, the crown was gone, and",
    "Max did not want to share his toys. His friend Anna felt",
    "In the morning, the birds sang a happy song. A little girl",
    "Once upon a time, a lonely tree stood on a hill. One spring,",
    "Ben and Mia found a map in the attic. The map showed",
]

TRACK1 = [
    ("baseline-9m-s42", "configs/tinylm_9m.yaml", "checkpoints/developmental"),
    ("t1-3m", "configs/tinylm_3m.yaml", "runs/tinylm-t1-3m/checkpoints/developmental"),
    ("t1-9m-s101", "configs/tinylm_9m.yaml", "runs/tinylm-t1-9m-s101/checkpoints/developmental"),
    ("t1-9m-s202", "configs/tinylm_9m.yaml", "runs/tinylm-t1-9m-s202/checkpoints/developmental"),
    ("t1-9m-modern", "configs/tinylm_9m_modern.yaml", "runs/tinylm-t1-9m-modern/checkpoints/developmental"),
    ("t1-18m", "configs/tinylm_18m.yaml", "runs/tinylm-t1-18m/checkpoints/developmental"),
    ("t1-18m-modern", "configs/tinylm_18m_modern.yaml", "runs/tinylm-t1-18m-modern/checkpoints/developmental"),
]
BASELINE_DEV_TOKENS = [4_000_000, 12_000_000, 50_000_000]


def story_jobs():
    jobs = []
    for name, cfg, d in TRACK1:
        cks = sorted((REPO / d).glob("tokens_*.safetensors"))
        if cks:
            jobs.append((name, cfg, cks[-1]))
    base = REPO / TRACK1[0][2]
    for t in BASELINE_DEV_TOKENS:
        cks = sorted(base.glob("tokens_*.safetensors"), key=lambda p: abs(int(p.stem.split("_")[1]) - t))
        if cks:
            tok = int(cks[0].stem.split("_")[1])
            jobs.append((f"baseline-9m-s42@{tok // 1_000_000}M", TRACK1[0][1], cks[0]))
    return jobs


def gen_stories(device, out_dir: Path):
    tok = Tokenizer.from_file(str(REPO / "data/artifacts/tokenizer.json"))
    rows = []
    for name, cfg_rel, ck in story_jobs():
        cfg = ModelConfig.from_dict(yaml.safe_load((REPO / cfg_rel).read_text())["model"])
        m = load_model(cfg, ck, device)
        for i, p in enumerate(PROMPTS):
            text, n_new = generate_story(m, tok, p, device, seed=1000 + i)
            rows.append({"model": name, "checkpoint": ck.name, "prompt_id": i, "prompt": p, "story": text, "new_tokens": n_new})
        print(f"generated {len(PROMPTS)} stories: {name} ({ck.name})", flush=True)
        del m
        torch.cuda.empty_cache()
    rng = random.Random(7)
    rng.shuffle(rows)
    ids = rng.sample(range(10_000, 99_999), len(rows))
    blinded, key = [], {}
    for sid, r in zip(ids, rows):
        blinded.append({"id": f"S{sid}", "prompt": r["prompt"], "story": r["story"]})
        key[f"S{sid}"] = {k: r[k] for k in ("model", "checkpoint", "prompt_id", "new_tokens")}
    (out_dir / "stories_blinded.jsonl").write_text("".join(json.dumps(b) + "\n" for b in blinded))
    (out_dir / "stories_key.json").write_text(json.dumps(key, indent=1))
    print(f"wrote {len(blinded)} blinded stories", flush=True)


@torch.no_grad()
def neuron_contexts(device, out_dir: Path, n_top=20, ctx=12):
    run = REPO / "runs/tinylm-25m-diloco"
    data = run / "data/artifacts_multidomain"
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    cfg = ModelConfig.from_dict(yaml.safe_load((REPO / "configs/tinylm_25m_diloco.yaml").read_text())["model"])
    m = load_model(cfg, list_track2_checkpoints(run)[-1], device)
    T = cfg.seq_len

    def seqs(fname, start_seq, n):
        arr = np.memmap(data / fname, dtype=np.uint16, mode="r")
        return torch.from_numpy(np.stack([np.asarray(arr[(start_seq + i) * T:(start_seq + i + 1) * T], dtype=np.int64) for i in range(n)]))

    doms = {"cosmopedia": "val_cosmopedia.bin", "fineweb": "val_fineweb.bin", "python": "val_python.bin"}
    # split A (seqs 0..63): Cohen's d (same as eval); split B (64..127): explain contexts; split C (128..191): held-out
    def acts(x):
        out = []
        for i in range(0, len(x), 16):
            cache = {}
            m(x[i:i + 16].to(device), cache=cache)
            out.append(torch.stack([cache[f"mlp_post.{l}"].float().cpu() for l in range(cfg.n_layer)], 0))  # (L,B,T,F)
        return torch.cat(out, 1)

    A = {d: seqs(f, 0, 64) for d, f in doms.items()}
    code = acts(A["python"])
    prose = acts(torch.cat([A["cosmopedia"], A["fineweb"]]))
    mc, vc = code.mean((1, 2)), code.var((1, 2))
    mp, vp = prose.mean((1, 2)), prose.var((1, 2))
    d = (mc - mp) / torch.sqrt(0.5 * (vc + vp) + 1e-8)  # (L, F)
    del code, prose
    flat = d.flatten()
    order = flat.argsort(descending=True)
    F_ = cfg.d_ff
    py = [(int(i) // F_, int(i) % F_, float(flat[i])) for i in order[:n_top]]
    pr = [(int(i) // F_, int(i) % F_, float(flat[i])) for i in order.flip(0)[:n_top]]

    def contexts(x, a, l, j, k, pick="top", rng=None):
        v = a[l, :, :, j]  # (B,T)
        if pick == "top":
            idx = v.flatten().argsort(descending=True)[: k * 4]
        else:
            idx = torch.tensor(rng.sample(range(v.numel()), k * 4))
        res, used = [], set()
        for f in idx.tolist():
            b, t = divmod(f, v.shape[1])
            if (b, t // 8) in used:
                continue
            used.add((b, t // 8))
            lo, hi = max(0, t - ctx), min(T, t + 4)
            left = tok.decode(x[b, lo:t].tolist())
            cur = tok.decode([int(x[b, t])])
            right = tok.decode(x[b, t + 1:hi].tolist())
            res.append({"text": f"{left}[[{cur}]]{right}", "activation": round(float(v[b, t]), 3)})
            if len(res) == k:
                break
        return res

    Bx = torch.cat([seqs(f, 64, 32) for f in doms.values()])
    Cx = torch.cat([seqs(f, 128, 32) for f in doms.values()])
    Ba, Ca = acts(Bx), acts(Cx)
    rng = random.Random(11)
    neurons = []
    for kind, lst in (("python", py), ("prose", pr)):
        for l, j, dv in lst:
            nid = f"L{l}N{j}"
            hold = [dict(c, label=1) for c in contexts(Cx, Ca, l, j, 5, "top")] + \
                   [dict(c, label=0) for c in contexts(Cx, Ca, l, j, 5, "random", rng)]
            rng.shuffle(hold)
            neurons.append({"id": nid, "kind": kind, "cohens_d": round(dv, 3),
                            "explain_contexts": contexts(Bx, Ba, l, j, 15, "top"),
                            "holdout": hold})
    (out_dir / "neuron_contexts.json").write_text(json.dumps(neurons, indent=1))
    print(f"wrote contexts for {len(neurons)} neurons; top python {[n['id'] for n in neurons[:3]]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/track4")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    gen_stories(device, args.out_dir)
    neuron_contexts(device, args.out_dir)


if __name__ == "__main__":
    main()
