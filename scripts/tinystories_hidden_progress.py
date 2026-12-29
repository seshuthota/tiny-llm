"""EXTENSION_PLAN Exp E: what improves during Track 1's 12M -> 100M-token plateau of the diagnostics?

Model: baseline-9m-s42 (configs/tinylm_9m.yaml), all 15 developmental checkpoints in checkpoints/developmental/.
Data: the official TinyStories validation split (TinyStories-valid.txt, Hugging Face cache), never trained on.
12,000 stories, each the first <= 255 tokens after an EOS.

Per checkpoint:
  1. Loss split by token type:
     - frequency band (val-set unigram rank: top-100, 100-1000, rarer);
     - position in the story (1-31, 32-127, 128-255);
     - first occurrence in the story vs a token already seen earlier in the same story (in-context reuse);
     - character names: capitalised word-initial tokens that are not sentence-initial, split into first mention
       vs later mentions (entity retrieval).
  2. Entity probe: from the residual stream at a late position (>= 40 tokens after the first named character's
     first mention, before any later mention), a linear probe predicts which of the 16 commonest first names was
     mentioned. Trained on 70% of eligible stories, tested on 30%; after each block. Chance = majority-class rate.
  3. Linear CKA of the last block's residual (before the final norm) (all positions, 300 stories) between neighbouring checkpoints.

Usage: PYTHONPATH=. .venv-gpu/bin/python scripts/tinystories_hidden_progress.py
Output: results/followups/tinystories_hidden_progress.json, results/figures/tinystories_hidden_progress.png
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.config import ModelConfig  # noqa: E402
from model.transformer import TinyLM  # noqa: E402

N_STORIES, T = 12000, 256
OUT = REPO / "results/followups/tinystories_hidden_progress.json"
FIG = REPO / "results/figures/tinystories_hidden_progress.png"


def load_stories():
    p = hf_hub_download("roneneldan/TinyStories", "TinyStories-valid.txt", repo_type="dataset")
    text = Path(p).read_text(encoding="utf-8", errors="ignore")
    return [s.strip() for s in text.split("<|endoftext|>") if len(s.strip()) > 200]


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(REPO / "data/artifacts/tokenizer.json"))
    cfg = ModelConfig.from_dict(yaml.safe_load((REPO / "configs/tinylm_9m.yaml").read_text())["model"])
    stories = load_stories()[:N_STORIES]
    encs = [tok.encode(s, add_special_tokens=False) for s in stories]
    x = torch.zeros(len(encs), T, dtype=torch.long)  # EOS = 0 at position 0
    valid = torch.zeros(len(encs), T, dtype=torch.bool)
    for i, e in enumerate(encs):
        ids = e.ids[:T - 1]
        x[i, 1:1 + len(ids)] = torch.tensor(ids)
        valid[i, 1:1 + len(ids)] = True

    # token categories (for target position t, i.e. predicting x[:, t])
    freq = Counter(int(t) for t in x[valid].tolist())
    rank = {t: r for r, (t, _) in enumerate(freq.most_common())}
    R = torch.tensor([[rank.get(int(t), 10**6) for t in row] for row in x.tolist()])
    pos = torch.arange(T).expand_as(x)
    seen = torch.zeros_like(valid)
    for i in range(len(x)):
        s = set()
        for t in range(1, T):
            if not valid[i, t]:
                break
            seen[i, t] = int(x[i, t]) in s
            s.add(int(x[i, t]))
    # names: decoded token starts with a space + capital letter, previous token not sentence-ending punctuation
    vocab_str = {i: tok.decode([i]) for i in range(cfg.vocab_size)}
    is_cap = torch.tensor([[bool(re.match(r"^ [A-Z][a-z]+$", vocab_str[int(t)])) for t in row] for row in x.tolist()])
    prev_end = torch.zeros_like(is_cap)
    prev_end[:, 1:] = torch.tensor([[vocab_str[int(t)].strip()[-1:] in (".", "!", "?", '"', "") for t in row]
                                    for row in x[:, :-1].tolist()])
    is_name = is_cap & ~prev_end & valid
    masks = {
        "all": valid,
        "freq_top100": valid & (R < 100), "freq_100_1000": valid & (R >= 100) & (R < 1000), "freq_rare": valid & (R >= 1000),
        "pos_1_31": valid & (pos < 32), "pos_32_127": valid & (pos >= 32) & (pos < 128), "pos_128_255": valid & (pos >= 128),
        "first_occurrence": valid & ~seen, "seen_in_story": valid & seen,
        "name_first_mention": is_name & ~seen, "name_later_mention": is_name & seen,
    }
    counts = {k: int(v[:, 1:].sum()) for k, v in masks.items()}

    # entity probe set: first name (among the 16 commonest names) and a position >= 40 tokens later, before re-mention
    first_names = []
    for i in range(len(x)):
        idx = torch.nonzero(is_name[i]).flatten().tolist()
        first_names.append((int(x[i, idx[0]]), idx[0]) if idx else None)
    top_names = [t for t, _ in Counter(f[0] for f in first_names if f).most_common(16)]
    probe_rows, probe_pos, probe_y = [], [], []
    for i, f in enumerate(first_names):
        if not f or f[0] not in top_names:
            continue
        name_tok, p0 = f
        later = [p for p in range(p0 + 1, T) if int(x[i, p]) == name_tok]
        stop = (later[0] - 1) if later else int(valid[i].sum())
        p = min(p0 + 60, stop)
        if p - p0 >= 40:
            probe_rows.append(i); probe_pos.append(p); probe_y.append(top_names.index(name_tok))
    probe_rows_t, probe_pos_t, probe_y_t = torch.tensor(probe_rows), torch.tensor(probe_pos), torch.tensor(probe_y)
    n_tr = int(0.7 * len(probe_rows))
    majority = float(np.bincount(probe_y[n_tr:]).max() / len(probe_y[n_tr:]))

    ck = sorted((REPO / "checkpoints/developmental").glob("tokens_*.safetensors"), key=lambda p: int(p.stem.split("_")[1]))
    rows, prev_rep = [], None
    cka_idx = torch.arange(300)
    for path in ck:
        tokens = int(path.stem.split("_")[1])
        m = TinyLM(cfg).to(dev)
        sd = load_file(str(path))
        if "lm_head.weight" not in sd:
            sd["lm_head.weight"] = sd["tok_emb.weight"]
        m.load_state_dict(sd)
        m.eval()
        nll = torch.zeros(len(x), T)
        feats = {l: [] for l in range(cfg.n_layer)}
        rep_final = []
        with torch.no_grad():
            for i in range(0, len(x), 50):
                cache: dict = {}
                hooks = {f"resid_post.{l}": (lambda t, l=l: cache.__setitem__(f"resid_post.{l}", t) or t)
                         for l in range(cfg.n_layer)}  # record residuals only; keeps the fused SDPA path
                xb = x[i:i + 50].to(dev)
                lg, _ = m(xb, hooks=hooks, doc_masking=True)
                lp = F.log_softmax(lg.float(), -1)
                nll[i:i + 50, 1:] = (-lp[:, :-1].gather(-1, xb[:, 1:].unsqueeze(-1)).squeeze(-1)).cpu()
                sel = (probe_rows_t >= i) & (probe_rows_t < i + 50)
                for l in range(cfg.n_layer):
                    r = cache[f"resid_post.{l}"]
                    feats[l].append(r[probe_rows_t[sel] - i, probe_pos_t[sel]].float().cpu())
                if i < 300:
                    rep_final.append(cache[f"resid_post.{cfg.n_layer - 1}"][:, 1:].float().reshape(-1, cfg.d_model).cpu())
                del cache
        rec = {"tokens": tokens, "loss": {k: round(float(nll[:, 1:][v[:, 1:]].mean()), 4) for k, v in masks.items()}}
        probe = {}
        for l in range(cfg.n_layer):
            X = torch.cat(feats[l])
            mu, sd_ = X[:n_tr].mean(0), X[:n_tr].std(0) + 1e-5
            X = ((X - mu) / sd_).to(dev)
            Y = probe_y_t.to(dev)
            W = torch.zeros(cfg.d_model, len(top_names), device=dev, requires_grad=True)
            b = torch.zeros(len(top_names), device=dev, requires_grad=True)
            opt = torch.optim.Adam([W, b], lr=1e-2, weight_decay=1e-3)
            for _ in range(400):
                loss = F.cross_entropy(X[:n_tr] @ W + b, Y[:n_tr])
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                probe[str(l)] = round(float(((X[n_tr:] @ W + b).argmax(-1) == Y[n_tr:]).float().mean()), 4)
        rec["entity_probe_acc"] = probe
        rep = torch.cat(rep_final)
        if prev_rep is not None:
            A, B = rep - rep.mean(0), prev_rep - prev_rep.mean(0)
            rec["cka_vs_previous"] = round(float((A.T @ B).norm() ** 2 / ((A.T @ A).norm() * (B.T @ B).norm())), 4)
        prev_rep = rep
        rows.append(rec)
        print(f"{tokens/1e6:6.1f}M | loss all {rec['loss']['all']:.3f} rare {rec['loss']['freq_rare']:.3f} "
              f"seen {rec['loss']['seen_in_story']:.3f} name-later {rec['loss']['name_later_mention']:.3f} "
              f"| probe best {max(probe.values()):.3f} | cka {rec.get('cka_vs_previous', 0):.3f}", flush=True)
        del m
    OUT.write_text(json.dumps({"model": "baseline-9m-s42", "n_stories": len(x), "token_counts": counts,
                               "probe": {"n_train": n_tr, "n_test": len(probe_y) - n_tr, "n_names": len(top_names),
                                         "names": [vocab_str[t] for t in top_names], "majority_baseline": round(majority, 4)},
                               "rows": rows}, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tk = [r["tokens"] / 1e6 for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    for k in ("all", "freq_top100", "freq_100_1000", "freq_rare", "seen_in_story", "first_occurrence",
              "name_first_mention", "name_later_mention"):
        ax[0].plot(tk, [r["loss"][k] for r in rows], label=k, marker=".")
    ax[0].set_xscale("log"); ax[0].set_title("val loss by token type"); ax[0].legend(fontsize=7)
    # loss drop relative to the 12M checkpoint, to show what keeps improving during the plateau
    i12 = min(range(len(rows)), key=lambda i: abs(rows[i]["tokens"] - 12e6))
    for k in ("freq_top100", "freq_100_1000", "freq_rare", "seen_in_story", "first_occurrence", "name_later_mention",
              "pos_1_31", "pos_128_255"):
        ax[1].plot(tk[i12:], [rows[i12]["loss"][k] - r["loss"][k] for r in rows[i12:]], label=k, marker=".")
    ax[1].set_title("loss improvement since 12M tokens (nats)"); ax[1].legend(fontsize=7)
    for l in range(cfg.n_layer):
        ax[2].plot(tk, [r["entity_probe_acc"][str(l)] for r in rows], label=f"after block {l}")
    ax[2].axhline(majority, color="grey", ls="--", lw=0.8)
    ax[2].set_xscale("log"); ax[2].set_title("probe: which name was mentioned >= 40 tokens ago"); ax[2].legend(fontsize=7)
    for a in ax:
        a.axvspan(12, 100, color="orange", alpha=0.08)
        a.set_xlabel("tokens (M)")
    fig.suptitle("Track 1 baseline-9m: what improves while the diagnostics plateau (shaded: 12M-100M)")
    fig.tight_layout()
    fig.savefig(FIG, dpi=110)
    print(f"wrote {OUT} and {FIG}")


if __name__ == "__main__":
    main()
