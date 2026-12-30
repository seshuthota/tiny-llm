"""Extract the real numbers shown in the induction-head explainer video.

Run with the GPU environment:
    PYTHONPATH=. .venv-gpu/bin/python scripts/videos/induction_data.py

Writes scripts/videos/data/induction.json. Everything the video shows about
the model comes from this file, which in turn comes from the checkpoints of
runs/local-24m-py20-s42 (REPORT.md §6) and its follow-up ablations.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer

from model.config import ModelConfig
from model.transformer import TinyLM

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "runs/local-24m-py20-s42"
CKPT_DIR = RUN / "checkpoints/developmental"
TOK = REPO / "data/artifacts_local_py20/tokenizer.json"
FOLLOWUPS = REPO / "results/extension/local-24m-py20-s42/b360/followups.json"
OUT = REPO / "scripts/videos/data/induction.json"
LAYER, HEAD = 4, 2  # top random-token induction head of this run at 360M (REPORT.md §6.1)
MAX_TOKENS = 360_000_000

# Sentences with a made-up name, so that meaning can't predict the name:
# only copying from earlier in the text can.
CANDIDATES = [
    "Mrs. Plimbott lives next to the bakery. Every morning, the baker waves to Mrs. Plimbott",
    "The old lighthouse keeper was called Tobias Quenwright. Children loved visiting Tobias Quenwright",
    "My neighbour owns a dog named Fizzlewick. Yesterday I took Fizzlewick",
]


def load(cfg: ModelConfig, path: Path, dev: torch.device) -> TinyLM:
    m = TinyLM(cfg)
    sd = load_file(str(path))
    if "lm_head.weight" not in sd and cfg.tie_embeddings:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    m.load_state_dict(sd, strict=True)
    return m.to(dev).eval()


def checkpoints() -> list[tuple[int, Path]]:
    out = []
    for p in sorted(CKPT_DIR.glob("round_*_tokens_*.safetensors")):
        tok = int(re.search(r"tokens_(\d+)", p.name).group(1))
        if tok <= MAX_TOKENS + 1_000_000:
            out.append((tok, p))
    return sorted(out)


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig.from_dict(yaml.safe_load((REPO / "configs/tinylm_25m_diloco.yaml").read_text())["model"])
    tok = Tokenizer.from_file(str(TOK))
    cks = checkpoints()
    final = load(cfg, cks[-1][1], dev)

    # --- 1. A real sentence with a made-up name (final checkpoint) ---------
    sentences = []
    for text in CANDIDATES:
        enc = tok.encode(text)
        ids = enc.ids
        # split off the made-up name's tokens at the end: predict them one by one
        x = torch.tensor([ids], device=dev)
        cache: dict[str, torch.Tensor] = {}
        logits, _ = final(x, cache=cache)
        probs = logits[0].float().softmax(-1)
        att = cache[f"attn_pattern.{LAYER}"][0, HEAD].float().cpu()
        rows = []
        for i in range(len(ids) - 1):
            p = probs[i]
            top = torch.topk(p, 5)
            rows.append({
                "pos": i,
                "next_true": tok.decode([ids[i + 1]]),
                "p_true": round(float(p[ids[i + 1]]), 4),
                "top5": [[tok.decode([int(t)]), round(float(v), 4)] for v, t in zip(top.values, top.indices)],
            })
        sentences.append({
            "text": text,
            "tokens": [tok.decode([t]) for t in ids],
            "ids": ids,
            "attn_head": att.tolist(),
            "predictions": rows,
        })

    # --- 1b. "A model guesses the next word": real top guesses ---------------
    nw_text = "Yesterday I walked my dog to the"
    nw_ids = tok.encode(nw_text).ids
    lg, _ = final(torch.tensor([nw_ids], device=dev))
    pr = lg[0, -1].float().softmax(-1)
    top = torch.topk(pr, 8)
    next_word = {"text": nw_text, "top": [[tok.decode([int(t)]), round(float(v), 4)] for v, t in zip(top.values, top.indices)]}

    # --- 2. Repeated random tokens, one small example, across training -----
    g = torch.Generator().manual_seed(7)
    seg_len = 8
    seg = torch.randint(10, cfg.vocab_size, (1, seg_len), generator=g)
    ex = torch.cat([seg, seg], 1).to(dev)
    ex_tokens = [tok.decode([int(t)]) for t in ex[0].tolist()]

    # Metrics on 64 sequences of 32 random tokens repeated twice (same design as the eval probe)
    gb = torch.Generator().manual_seed(42)
    S = 32
    bseg = torch.randint(10, cfg.vocab_size, (64, S), generator=gb)
    batch = torch.cat([bseg, bseg], 1).to(dev)
    q = torch.arange(S, 2 * S - 1, device=dev)

    timeline = []
    for tokens, path in cks:
        m = load(cfg, path, dev)
        cache = {}
        m(ex, cache=cache)
        att = cache[f"attn_pattern.{LAYER}"][0, HEAD].float().cpu()
        cache = {}
        logits, _ = m(batch, cache=cache)
        lp = logits.float().log_softmax(-1)
        a = cache[f"attn_pattern.{LAYER}"][:, HEAD]
        ind = float(a[:, q, q - S + 1].mean())
        # Probability of the correct next token, first copy vs second copy
        tgt1 = batch[:, 1:S]
        p1 = lp[:, : S - 1].gather(-1, tgt1.unsqueeze(-1)).exp().mean()
        tgt2 = batch[:, S + 1 :]
        p2 = lp[:, S : 2 * S - 1].gather(-1, tgt2.unsqueeze(-1)).exp().mean()
        acc2 = (lp[:, S : 2 * S - 1].argmax(-1) == tgt2).float().mean()
        timeline.append({
            "tokens": tokens,
            "attn_example": att.tolist(),
            "induction_score": round(ind, 4),
            "p_correct_first_copy": round(float(p1), 5),
            "p_correct_second_copy": round(float(p2), 4),
            "top1_second_copy": round(float(acc2), 4),
        })
        print(f"{tokens/1e6:6.0f}M  L{LAYER}H{HEAD} induction {ind:.3f}  p(2nd copy) {float(p2):.3f}  top1 {float(acc2):.3f}")
        del m

    # --- 3. Ablation results (already computed by scripts/track2_followups.py)
    f = json.load(open(FOLLOWUPS))
    abl = f["ablation"]
    keys = {k: k for k in abl}
    top3 = next(k for k in keys if k.startswith("induction_top3"))
    rnd = next(k for k in keys if k.startswith("random_x3"))
    def summ(k):
        r = abl[k]
        return {
            "heads": r["heads"],
            "order_gain": {d: r["natural"][d]["order_gain"] for d in ("cosmopedia", "fineweb", "python")},
            "random_copy_gain": r["random_copy_64"]["copy_gain"],
            "random_copy_top1": r["random_copy_64"]["acc_last"],
        }
    ablation = {"none": summ("none"), "top3": summ(top3), "random3": summ(rnd), "method": f.get("ablation_method")}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        "run": str(RUN.relative_to(REPO)),
        "head": f"L{LAYER}H{HEAD}",
        "next_word": next_word,
        "sentences": sentences,
        "random_example": {"seg_len": seg_len, "tokens": ex_tokens},
        "timeline": timeline,
        "ablation": ablation,
    }, open(OUT, "w"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
