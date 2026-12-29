"""Follow-up 2: in-context copying on NATURAL text, across every developmental checkpoint of every run.

For N held-out TinyStories validation stories, take the first S tokens as a segment `seg` and build:
  repeat : [EOS] seg seg          -> exact repetition (needs sequence copying / induction)
  bag    : [EOS] shuffle(seg) seg -> same words already seen, but order destroyed (controls for word priming)
  fresh  : [EOS] other_seg seg    -> unrelated story first (controls for position / context-length effects)
Metrics on the second `seg`: mean loss and top-1 accuracy under each condition, plus
  copy_gain   = loss(fresh) - loss(repeat)     total benefit from having seen the exact text
  order_gain  = loss(bag)   - loss(repeat)     benefit that specifically requires token ORDER (induction-like)
  induction attention per head on natural text: attn from position t in copy 2 to (t - S + 1), the token after
  the previous occurrence; also the same random-token score used by Phase 3 for comparison.
"""
import json, sys, time, random
from pathlib import Path
import torch, yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.config import ModelConfig
from model.transformer import TinyLM

S, N = 100, 128

RUNS = [
    ("baseline-9m-s42", "configs/tinylm_9m.yaml", "checkpoints/developmental"),
    ("t1-3m", "configs/tinylm_3m.yaml", "runs/tinylm-t1-3m/checkpoints/developmental"),
    ("t1-9m-s101", "configs/tinylm_9m.yaml", "runs/tinylm-t1-9m-s101/checkpoints/developmental"),
    ("t1-9m-s202", "configs/tinylm_9m.yaml", "runs/tinylm-t1-9m-s202/checkpoints/developmental"),
    ("t1-9m-modern", "configs/tinylm_9m_modern.yaml", "runs/tinylm-t1-9m-modern/checkpoints/developmental"),
    ("t1-18m", "configs/tinylm_18m.yaml", "runs/tinylm-t1-18m/checkpoints/developmental"),
    ("t1-18m-modern", "configs/tinylm_18m_modern.yaml", "runs/tinylm-t1-18m-modern/checkpoints/developmental"),
]


def build_inputs(stories_path):
    tok = Tokenizer.from_file(str(REPO / "data/artifacts/tokenizer.json"))
    stories = json.loads(Path(stories_path).read_text())
    segs = []
    for s in stories:
        ids = tok.encode(s, add_special_tokens=False).ids
        if len(ids) >= S:
            segs.append(ids[:S])
        if len(segs) == N:
            break
    assert len(segs) == N, len(segs)
    rng = random.Random(0)
    seg = torch.tensor(segs)
    shuf = torch.stack([seg[i][torch.tensor(rng.sample(range(S), S))] for i in range(N)])
    other = seg.roll(1, dims=0)
    eos = torch.zeros(N, 1, dtype=torch.long)
    return {
        "repeat": torch.cat([eos, seg, seg], 1),
        "bag": torch.cat([eos, shuf, seg], 1),
        "fresh": torch.cat([eos, other, seg], 1),
    }


@torch.no_grad()
def evaluate(model, inputs, vocab):
    res = {}
    # second segment occupies positions S+1 .. 2S; predictions for tokens S+2..2S come from positions S+1..2S-1
    for cond, x in inputs.items():
        cache = {} if cond == "repeat" else None
        logits = model(x, cache=cache)[0] if cache is not None else model(x)[0]
        lp = torch.log_softmax(logits.float(), -1)
        pred_pos = torch.arange(S + 1, 2 * S)
        tgt = x[:, pred_pos + 1]
        nll = -lp[:, pred_pos].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        res[f"loss_{cond}"] = float(nll.mean())
        res[f"acc_{cond}"] = float((logits[:, pred_pos].argmax(-1) == tgt).float().mean())
        if cond == "repeat":
            best, grid = 0.0, []
            for l in range(model.config.n_layer):
                pat = cache[f"attn_pattern.{l}"]  # (B, H, T, T)
                q = torch.arange(S + 1, 2 * S + 1)
                k = q - S + 1
                sc = pat[:, :, q, k].mean(dim=(0, 2))  # (H,)
                grid.append([round(float(v), 4) for v in sc])
            flat = [(v, l, h) for l, row in enumerate(grid) for h, v in enumerate(row)]
            v, l, h = max(flat)
            res["nat_induction_max"], res["nat_induction_head"], res["nat_induction_grid"] = v, f"L{l}H{h}", grid
    # random-token induction for comparison (same construction as Phase 3 compute_induction_scores)
    g = torch.Generator().manual_seed(42)
    half = 40
    r = torch.randint(1, vocab, (16, half), generator=g)
    xr = torch.cat([torch.zeros(16, 1, dtype=torch.long), r, r], 1)
    cache = {}
    model(xr, cache=cache)
    q = torch.arange(1 + half, 1 + 2 * half)
    k = q - half + 1
    best = 0.0
    for l in range(model.config.n_layer):
        best = max(best, float(cache[f"attn_pattern.{l}"][:, :, q, k].mean(dim=(0, 2)).max()))
    res["rand_induction_max"] = best
    res["copy_gain"] = res["loss_fresh"] - res["loss_repeat"]
    res["order_gain"] = res["loss_bag"] - res["loss_repeat"]
    return res


def main():
    stories_path, out_path = sys.argv[1], Path(sys.argv[2])
    inputs = build_inputs(stories_path)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name, cfg_rel, dev in RUNS:
        d = REPO / dev
        cks = sorted(d.glob("tokens_*.safetensors")) if d.exists() else []
        if not cks:
            print(f"skip {name}: no checkpoints", flush=True)
            continue
        if name in results and len(results[name]) == len(cks):
            print(f"skip {name}: already done", flush=True)
            continue
        cfg = ModelConfig.from_dict(yaml.safe_load((REPO / cfg_rel).read_text())["model"])
        rows, t0 = [], time.time()
        for ck in cks:
            m = TinyLM(cfg)
            sd = load_file(str(ck))
            if "lm_head.weight" not in sd and cfg.tie_embeddings:
                sd["lm_head.weight"] = sd["tok_emb.weight"]
            m.load_state_dict(sd, strict=True)
            m.eval()
            r = evaluate(m, inputs, cfg.vocab_size)
            r["tokens"] = int(ck.stem.split("_")[1])
            rows.append(r)
            print(f"{name} {r['tokens']/1e6:6.1f}M fresh={r['loss_fresh']:.2f} bag={r['loss_bag']:.2f} repeat={r['loss_repeat']:.2f} "
                  f"acc_rep={r['acc_repeat']:.2f} order_gain={r['order_gain']:.2f} natInd={r['nat_induction_max']:.3f}({r['nat_induction_head']}) "
                  f"randInd={r['rand_induction_max']:.3f}", flush=True)
        results[name] = rows
        out_path.write_text(json.dumps(results, indent=1))
        print(f"{name} done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
