"""Follow-up 1: position-specific activation patching.

For each model: patch clean -> corrupted at
  * ALL positions   (reproduces Phase 3's method, aligned pairs only)
  * CHANGED positions (tokens that differ between clean/corrupted; aligned pairs only)
  * FINAL position  (clean last token -> corrupted last token; all pairs)
for: residual stream (resid_pre.L, resid_post.last), MLP hidden (mlp_post.L), attention heads (attn_z.L[h]).

Restoration is reported as a ratio of means: (mean patched LD - mean corr LD) / (mean clean LD - mean corr LD),
which is robust to pairs with tiny clean-corrupted gaps (the per-pair mean used in Phase 3 is not).
"""
import json, sys, time
from pathlib import Path
import torch, yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.config import ModelConfig
from model.transformer import TinyLM

CATS = ["entity_tracking", "pronoun_resolution", "causal_continuation", "narrative_consistency"]

MODELS = [
    ("baseline-9m-s42", "configs/tinylm_9m.yaml", "checkpoints/developmental/tokens_0100000000.safetensors"),
    ("t1-9m-s101", "configs/tinylm_9m.yaml", "runs/tinylm-t1-9m-s101/checkpoints/developmental/tokens_0090013696.safetensors"),
    ("t1-9m-s202", "configs/tinylm_9m.yaml", "runs/tinylm-t1-9m-s202/checkpoints/developmental/tokens_0090013696.safetensors"),
    ("t1-9m-modern", "configs/tinylm_9m_modern.yaml", "runs/tinylm-t1-9m-modern/checkpoints/developmental/tokens_0090013696.safetensors"),
    ("t1-3m", "configs/tinylm_3m.yaml", "runs/tinylm-t1-3m/checkpoints/developmental/tokens_0090013696.safetensors"),
    # 18M runs: downloads only contain checkpoints up to 125M tokens (150M missing)
    ("t1-18m", "configs/tinylm_18m.yaml", "runs/tinylm-t1-18m/checkpoints/developmental/tokens_0125009920.safetensors"),
    ("t1-18m-modern", "configs/tinylm_18m_modern.yaml", "runs/tinylm-t1-18m-modern/checkpoints/developmental/tokens_0125009920.safetensors"),
]


def load(cfg_rel, ck_rel):
    cfg = ModelConfig.from_dict(yaml.safe_load((REPO / cfg_rel).read_text())["model"])
    m = TinyLM(cfg)
    sd = load_file(str(REPO / ck_rel))
    if "lm_head.weight" not in sd and cfg.tie_embeddings:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m, cfg


def pad(lists):
    T = max(len(x) for x in lists)
    out = torch.zeros(len(lists), T, dtype=torch.long)
    for i, x in enumerate(lists):
        out[i, : len(x)] = torch.tensor(x)
    return out, torch.tensor([len(x) for x in lists])


def main():
    tok = Tokenizer.from_file(str(REPO / "data/artifacts/tokenizer.json"))
    pairs = json.loads((REPO / "evaluation/diagnostics_data.json").read_text())
    for p in pairs:
        p["c"] = tok.encode(p["clean_prompt"], add_special_tokens=False).ids
        p["k"] = tok.encode(p["corrupted_prompt"], add_special_tokens=False).ids
        p["aligned"] = len(p["c"]) == len(p["k"])
        p["changed"] = [i for i, (a, b) in enumerate(zip(p["c"], p["k"])) if a != b] if p["aligned"] else []
    B = len(pairs)
    cpad, clen = pad([p["c"] for p in pairs])
    kpad, klen = pad([p["k"] for p in pairs])
    T = max(cpad.size(1), kpad.size(1))
    cpad = torch.nn.functional.pad(cpad, (0, T - cpad.size(1)))
    kpad = torch.nn.functional.pad(kpad, (0, T - kpad.size(1)))
    tgt = torch.tensor([p["target_id"] for p in pairs])
    dis = torch.tensor([p["distractor_id"] for p in pairs])
    bidx = torch.arange(B)
    aligned = torch.tensor([p["aligned"] for p in pairs])
    cat_idx = {c: torch.tensor([i for i, p in enumerate(pairs) if p["category"] == c]) for c in CATS}

    # index triples (batch, corr_pos, clean_pos) per patch mode
    modes = {"all": [], "changed": [], "final": []}
    for i, p in enumerate(pairs):
        modes["final"].append((i, len(p["k"]) - 1, len(p["c"]) - 1))
        if p["aligned"]:
            modes["all"] += [(i, t, t) for t in range(len(p["c"]))]
            modes["changed"] += [(i, t, t) for t in p["changed"]]
    modes = {k: torch.tensor(v).T for k, v in modes.items()}
    mode_pairs = {"all": aligned, "changed": aligned, "final": torch.ones(B, dtype=torch.bool)}

    def ld_of(logits, lengths):
        last = logits[bidx, lengths - 1]
        return (last[bidx, tgt] - last[bidx, dis]).double()

    results = {}
    for name, cfg_rel, ck_rel in MODELS:
        t0 = time.time()
        model, cfg = load(cfg_rel, ck_rel)
        L, H = cfg.n_layer, cfg.n_head
        with torch.no_grad():
            cache = {}
            clean_ld = ld_of(model(cpad, cache=cache)[0], clen)
            corr_ld = ld_of(model(kpad)[0], klen)

        def restoration(patched, sel):
            out = {}
            groups = {"overall": sel, **{c: torch.zeros(B, dtype=torch.bool).index_fill_(0, ix, True) & sel for c, ix in cat_idx.items()}}
            for g, m in groups.items():
                if m.sum() == 0:
                    out[g] = None
                    continue
                num = (patched[m] - corr_ld[m]).mean()
                den = (clean_ld[m] - corr_ld[m]).mean()
                out[g] = round(float(num / den), 4)
            return out

        def run_patch(key, mode, head=None):
            b, kp, cp = modes[mode]
            src = cache[key]

            def hook(z):
                z = z.clone()
                if head is None:
                    z[b, kp] = src[b, cp]
                else:
                    z[b, kp, head] = src[b, cp, head]
                return z

            with torch.no_grad():
                return ld_of(model(kpad, hooks={key: hook})[0], klen)

        def legacy_all_positions(key):
            # Phase 3's exact method: replace the whole tensor, per-pair mean restoration, all 200 pairs
            src = cache[key]
            with torch.no_grad():
                d = ld_of(model(kpad, hooks={key: lambda z: src})[0], klen)
            den = clean_ld - corr_ld
            v = den.abs() > 1e-6
            return round(float(torch.where(v, (d - corr_ld) / torch.where(v, den, torch.ones_like(den)), torch.zeros_like(d)).mean()), 4)

        r = {"clean_ld": round(float(clean_ld.mean()), 3), "corr_ld": round(float(corr_ld.mean()), 3),
             "n_aligned": int(aligned.sum()), "legacy_mlp_all_positions": [], "resid": {}, "mlp": {}, "heads": {}}
        for l in range(L):
            r["legacy_mlp_all_positions"].append(legacy_all_positions(f"mlp_post.{l}"))
        for mode in ["changed", "final"]:
            r["resid"][mode] = [restoration(run_patch(f"resid_pre.{l}", mode), mode_pairs[mode]) for l in range(L)] + \
                               [restoration(run_patch(f"resid_post.{L-1}", mode), mode_pairs[mode])]
        for mode in ["all", "changed", "final"]:
            r["mlp"][mode] = [restoration(run_patch(f"mlp_post.{l}", mode), mode_pairs[mode]) for l in range(L)]
        for mode in ["all", "final"]:
            r["heads"][mode] = [[restoration(run_patch(f"attn_z.{l}", mode, h), mode_pairs[mode]) for h in range(H)] for l in range(L)]
        results[name] = r
        print(f"{name} done in {time.time()-t0:.0f}s", flush=True)

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "exp1_patching.json")
    out.write_text(json.dumps(results, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
