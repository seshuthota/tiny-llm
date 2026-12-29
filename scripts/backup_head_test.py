"""Workstream 2.1: do Track 1 models have *backup heads*?

For each model and diagnostic category, take the top two heads by final-position patching restoration
(from results/followups/patching_position_specific.json) and run, on the clean prompts:

  * baseline              : logit diff (target - distractor) and per-head direct logit attribution (DLA)
  * ablate H1             : mean-ablate the top head (its z replaced by its mean over all clean tokens)
  * ablate H2             : mean-ablate the second head
  * ablate H1 + H2

Backup behaviour (Wang et al. 2022, IOI) shows up as other heads' DLA *rising* when H1 is removed, so the
logit diff drops by less than H1's own direct contribution. Reported per condition:
  ld_drop                 : baseline LD - ablated LD
  h1_direct               : H1's own DLA at baseline (what would be lost with no compensation)
  compensation            : h1_direct - ld_drop restricted to... reported as `direct_compensation` = sum of
                            other heads' DLA increase (positive = backup behaviour)
  top_backup_heads        : heads whose DLA rose most
  superadditivity         : drop(H1+H2) - [drop(H1) + drop(H2)]  (>0 means the two heads cover for each other)

DLA uses the final-norm scale from the *same* forward pass, so it is exact for the linear path through
ln_f (LayerNorm mean-centering included).

Usage: PYTHONPATH=. .venv/bin/python scripts/backup_head_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.config import ModelConfig  # noqa: E402
from model.transformer import TinyLM  # noqa: E402

PATCH_JSON = REPO / "results/followups/patching_position_specific.json"
OUT = REPO / "results/followups/backup_head_test.json"
CATS = ["entity_tracking", "pronoun_resolution", "causal_continuation", "narrative_consistency"]
MODELS = {
    "baseline-9m-s42": ("configs/tinylm_9m.yaml", "checkpoints/developmental/tokens_0100000000.safetensors"),
    "t1-3m": ("configs/tinylm_3m.yaml", "runs/tinylm-t1-3m/checkpoints/developmental/tokens_0090013696.safetensors"),
    "t1-9m-s101": ("configs/tinylm_9m.yaml", "runs/tinylm-t1-9m-s101/checkpoints/developmental/tokens_0090013696.safetensors"),
    "t1-9m-s202": ("configs/tinylm_9m.yaml", "runs/tinylm-t1-9m-s202/checkpoints/developmental/tokens_0090013696.safetensors"),
    "t1-9m-modern": ("configs/tinylm_9m_modern.yaml", "runs/tinylm-t1-9m-modern/checkpoints/developmental/tokens_0090013696.safetensors"),
    "t1-18m": ("configs/tinylm_18m.yaml", "runs/tinylm-t1-18m/checkpoints/developmental/tokens_0125009920.safetensors"),
    "t1-18m-modern": ("configs/tinylm_18m_modern.yaml", "runs/tinylm-t1-18m-modern/checkpoints/developmental/tokens_0125009920.safetensors"),
}


def load(cfg_rel: str, ck_rel: str) -> TinyLM:
    cfg = ModelConfig.from_dict(yaml.safe_load((REPO / cfg_rel).read_text())["model"])
    m = TinyLM(cfg)
    sd = load_file(str(REPO / ck_rel))
    if "lm_head.weight" not in sd and cfg.tie_embeddings:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    m.load_state_dict(sd, strict=True)
    return m.eval()


@torch.no_grad()
def run(model: TinyLM, x, lengths, tgt, dis, ablate: list[tuple[int, int]], means: dict):
    """Returns (logit diffs (B,), per-head DLA (L, H), cache)."""
    hooks = {}
    for (l, h) in ablate:
        prev = hooks.get(f"attn_z.{l}")

        def fn(z, l=l, h=h, prev=prev):
            z = prev(z) if prev else z.clone()
            z[:, :, h, :] = means[(l, h)]
            return z

        hooks[f"attn_z.{l}"] = fn
    cache: dict = {}
    logits, _ = model(x, cache=cache, hooks=hooks or None)
    b = torch.arange(x.size(0))
    last = lengths - 1
    ld = logits[b, last, tgt] - logits[b, last, dis]

    cfg = model.config
    L, H, C = cfg.n_layer, cfg.n_head, cfg.d_model
    dh = C // H
    resid = cache[f"resid_post.{L-1}"][b, last]  # (B, C), input to ln_f
    ln = model.ln_f
    if cfg.norm_type == "rmsnorm":
        scale = resid.pow(2).mean(-1, keepdim=True).add(ln.eps).rsqrt()
        center = False
    else:
        scale = (resid.var(-1, unbiased=False, keepdim=True) + ln.eps).rsqrt()
        center = True
    gamma = ln.weight
    direction = model.lm_head.weight[tgt] - model.lm_head.weight[dis]  # (B, C)
    dla = torch.zeros(L, H)
    for l in range(L):
        z = cache[f"attn_z.{l}"][b, last]  # (B, H, dh)
        W = model.blocks[l].attn.out_proj.weight  # (C, C)
        for h in range(H):
            c = z[:, h] @ W[:, h * dh:(h + 1) * dh].T  # (B, C)
            if center:
                c = c - c.mean(-1, keepdim=True)
            dla[l, h] = ((c * scale * gamma) * direction).sum(-1).mean()
    return ld, dla, cache


def main() -> None:
    patch = json.loads(PATCH_JSON.read_text())
    tok = Tokenizer.from_file(str(REPO / "data/artifacts/tokenizer.json"))
    pairs = json.loads((REPO / "evaluation/diagnostics_data.json").read_text())
    results = {}
    for name, (cfg_rel, ck_rel) in MODELS.items():
        if name not in patch:
            print(f"skip {name}: not in patching json", flush=True)
            continue
        model = load(cfg_rel, ck_rel)
        grid = patch[name]["heads"]["final"]
        results[name] = {}
        for cat in CATS:
            ps = [p for p in pairs if p["category"] == cat]
            ids = [tok.encode(p["clean_prompt"], add_special_tokens=False).ids for p in ps]
            T = max(map(len, ids))
            x = torch.zeros(len(ids), T, dtype=torch.long)
            for i, s in enumerate(ids):
                x[i, :len(s)] = torch.tensor(s)
            lengths = torch.tensor([len(s) for s in ids])
            tgt = torch.tensor([p["target_id"] for p in ps])
            dis = torch.tensor([p["distractor_id"] for p in ps])
            valid = torch.arange(T)[None, :] < lengths[:, None]  # (B, T) real tokens only

            ranked = sorted(((grid[l][h][cat], l, h) for l in range(len(grid)) for h in range(len(grid[0]))
                             if grid[l][h][cat] is not None), reverse=True)
            (_, l1, h1), (_, l2, h2) = ranked[0], ranked[1]
            ld0, dla0, cache = run(model, x, lengths, tgt, dis, [], {})
            means = {(l, h): cache[f"attn_z.{l}"][:, :, h][valid].mean(0) for (l, h) in [(l1, h1), (l2, h2)]}

            def summarize(ablate):
                ld, dla, _ = run(model, x, lengths, tgt, dis, ablate, means)
                delta = dla - dla0
                mask = torch.ones_like(delta, dtype=torch.bool)
                for (l, h) in ablate:
                    mask[l, h] = False
                ups = sorted(((float(delta[l, h]), l, h) for l in range(delta.size(0)) for h in range(delta.size(1))
                              if mask[l, h]), reverse=True)
                return {
                    "ld_mean": round(float(ld.mean()), 4),
                    "acc": round(float((ld > 0).float().mean()), 4),
                    "ld_drop": round(float(ld0.mean() - ld.mean()), 4),
                    "removed_direct": round(sum(float(dla0[l, h]) for (l, h) in ablate), 4),
                    "other_heads_dla_change": round(float(delta[mask].sum()), 4),
                    "top_backup_heads": [(f"L{l}H{h}", round(v, 4)) for v, l, h in ups[:4]],
                }

            r1 = summarize([(l1, h1)])
            r2 = summarize([(l2, h2)])
            r12 = summarize([(l1, h1), (l2, h2)])
            results[name][cat] = {
                "H1": f"L{l1}H{h1}", "H1_patch_restoration": ranked[0][0],
                "H2": f"L{l2}H{h2}", "H2_patch_restoration": ranked[1][0],
                "baseline": {"ld_mean": round(float(ld0.mean()), 4), "acc": round(float((ld0 > 0).float().mean()), 4),
                             "H1_direct": round(float(dla0[l1, h1]), 4), "H2_direct": round(float(dla0[l2, h2]), 4)},
                "ablate_H1": r1, "ablate_H2": r2, "ablate_H1_H2": r12,
                "superadditivity": round(r12["ld_drop"] - r1["ld_drop"] - r2["ld_drop"], 4),
            }
            b = results[name][cat]
            print(f"{name:16s} {cat:22s} H1={b['H1']}(rest {b['H1_patch_restoration']:.2f}, DLA {b['baseline']['H1_direct']:+.2f}) "
                  f"LD {b['baseline']['ld_mean']:.2f}->{r1['ld_mean']:.2f} (drop {r1['ld_drop']:+.2f}, others' DLA {r1['other_heads_dla_change']:+.2f}, "
                  f"top {r1['top_backup_heads'][0]}) | +H2={b['H2']} drop {r12['ld_drop']:+.2f} acc {b['baseline']['acc']:.2f}->{r12['acc']:.2f} "
                  f"superadd {b['superadditivity']:+.2f}", flush=True)
    OUT.write_text(json.dumps(results, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
