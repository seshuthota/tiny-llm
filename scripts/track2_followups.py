"""Track 2 follow-ups on the 24M 3-domain DiLoCo model.

1. Head ablation: mean-ablate the top induction head (L8H2), the top prev-token head, the top-3 natural-text
   induction heads, and random control heads. Measure natural-text order/copy gain per domain, per-domain val
   loss, and the random-token probe.
2. Random-token copying vs segment length and token distribution, at several checkpoints:
   uniform-random token ids vs tokens drawn from the real-text unigram distribution, 2 vs 3 repeats.

Usage:
  PYTHONPATH=. .venv-gpu/bin/python scripts/track2_followups.py --device cuda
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.config import ModelConfig  # noqa: E402
from scripts.eval_track2 import (  # noqa: E402
    list_track2_checkpoints, load_model, load_val_batches, parse_round_and_tokens, sample_natural_segments,
)

DOMAINS = {"cosmopedia": "val_cosmopedia.bin", "fineweb": "val_fineweb.bin", "python": "val_python.bin"}


def make_hooks(ablate: list[tuple[int, int]], means: dict[int, torch.Tensor]):
    by_layer: dict[int, list[int]] = {}
    for l, h in ablate:
        by_layer.setdefault(l, []).append(h)
    hooks = {}
    for l, hs in by_layer.items():
        def fn(z, hs=hs, l=l):
            z = z.clone()
            for h in hs:
                z[:, :, h, :] = means[l][h].to(z.dtype)
            return z
        hooks[f"attn_z.{l}"] = fn
    return hooks or None


def run(model, x, hooks=None, cache=None):
    logits, _ = model(x, cache=cache, hooks=hooks)
    return logits


@torch.no_grad()
def head_means(model, xs: list[torch.Tensor], device) -> dict[int, torch.Tensor]:
    n_layer = model.config.n_layer
    sums = {l: None for l in range(n_layer)}
    count = 0
    for x in xs:
        cache: dict[str, torch.Tensor] = {}
        run(model, x.to(device), cache=cache)
        for l in range(n_layer):
            z = cache[f"attn_z.{l}"].float()  # (B,T,H,dh)
            s = z.sum(dim=(0, 1))
            sums[l] = s if sums[l] is None else sums[l] + s
        count += x.shape[0] * x.shape[1]
    return {l: (sums[l] / count) for l in range(n_layer)}


def _avg(parts):
    out = {}
    for k, v in parts[0].items():
        if isinstance(v, (float, int)) and not isinstance(v, bool):
            out[k] = sum(p[k] for p in parts) / len(parts)
        elif isinstance(v, torch.Tensor):
            out[k] = torch.stack([p[k] for p in parts]).mean(0)
        elif isinstance(v, list) and v and isinstance(v[0], float):
            out[k] = [sum(p[k][i] for p in parts) / len(parts) for i in range(len(v))]
        else:
            out[k] = v
    return out


CHUNK = 32


def natural_probe(model, segs, device, hooks=None, seed=0, want_grid=False):
    parts = [_natural_probe(model, segs[i:i + CHUNK], device, hooks, seed + i, want_grid) for i in range(0, len(segs), CHUNK)]
    return _avg(parts)


@torch.no_grad()
def _natural_probe(model, segs, device, hooks=None, seed=0, want_grid=False):
    n, s = segs.shape
    eos_id = int(model.config.eos_token_id)
    g = torch.Generator().manual_seed(seed)
    shuf = torch.stack([segs[i][torch.randperm(s, generator=g)] for i in range(n)])
    other = segs.roll(1, dims=0)
    eos = torch.full((n, 1), eos_id, dtype=torch.long)
    conds = {"repeat": torch.cat([eos, segs, segs], 1), "bag": torch.cat([eos, shuf, segs], 1),
             "fresh": torch.cat([eos, other, segs], 1)}
    pred_pos = torch.arange(s + 1, 2 * s, device=device)
    out = {}
    for name, x in conds.items():
        x = x.to(device)
        cache = {} if (want_grid and name == "repeat") else None
        logits = run(model, x, hooks=hooks, cache=cache)
        lp = torch.log_softmax(logits.float(), -1)
        tgt = x[:, pred_pos + 1]
        out[f"loss_{name}"] = float((-lp[:, pred_pos].gather(-1, tgt.unsqueeze(-1))).mean())
        out[f"acc_{name}"] = float((logits[:, pred_pos].argmax(-1) == tgt).float().mean())
        if cache is not None:
            q = torch.arange(s + 1, 2 * s + 1, device=device)
            k = q - s + 1
            out["ind_grid"] = torch.stack([cache[f"attn_pattern.{l}"][:, :, q, k].mean(dim=(0, 2)).cpu()
                                           for l in range(model.config.n_layer)])
    out["copy_gain"] = out["loss_fresh"] - out["loss_repeat"]
    out["order_gain"] = out["loss_bag"] - out["loss_repeat"]
    return out


@torch.no_grad()
def domain_loss(model, batches, device, hooks=None):
    tot, n = 0.0, 0
    for x, y in batches:
        logits = run(model, x.to(device), hooks=hooks)
        loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), y.to(device).flatten(), reduction="sum")
        tot += float(loss)
        n += y.numel()
    return tot / n


def repeat_probe(model, device, seg_len, n_rep=2, dist="uniform", unigram=None, n=128, seed=42, hooks=None, want_grid=False):
    parts = [_repeat_probe(model, device, seg_len, n_rep, dist, unigram, CHUNK, seed + 1000 * i, hooks, want_grid) for i in range(n // CHUNK)]
    out = _avg(parts)
    if want_grid:
        grid = out.pop("grid")
        v, i = grid.view(-1).max(0)
        l, h = divmod(int(i), model.config.n_head)
        out["max_induction"], out["top_induction_head"] = float(v), f"L{l}H{h}"
    return out


@torch.no_grad()
def _repeat_probe(model, device, seg_len, n_rep=2, dist="uniform", unigram=None, n=128, seed=42, hooks=None, want_grid=False):
    """Random-token repeat probe. Scores the LAST copy of `seg` against a control where the last segment is
    new random tokens after the same prefix: copy_gain = loss(new last segment) - loss(repeated last segment)."""
    g = torch.Generator().manual_seed(seed + seg_len)
    V = model.config.vocab_size
    if dist == "uniform":
        seg = torch.randint(10, V, (n, seg_len), generator=g)
    else:  # sample token ids from real-text unigram distribution
        idx = torch.randint(0, len(unigram), (n, seg_len), generator=g)
        seg = unigram[idx]
        seg2 = unigram[torch.randint(0, len(unigram), (n, seg_len), generator=g)] if dist != "uniform" else None
    if dist == "uniform":
        seg2 = torch.randint(10, V, (n, seg_len), generator=g)
    eos = torch.full((n, 1), int(model.config.eos_token_id), dtype=torch.long)
    x = torch.cat([eos] + [seg] * n_rep, 1).to(device)
    xf = torch.cat([eos] + [seg] * (n_rep - 1) + [seg2], 1).to(device)  # control: last segment is NEW tokens
    cache = {} if want_grid else None
    logits = run(model, x, hooks=hooks, cache=cache)
    logits_f = run(model, xf, hooks=hooks)
    S = seg_len

    def score(lg, xx, start):  # predict tokens start+1 .. start+S-1 of the segment beginning at position `start`
        pos = torch.arange(start, start + S - 1, device=device)
        tgt = xx[:, pos + 1]
        tl = lg[:, pos].float()  # only the scored positions: bounded memory
        nll = -torch.log_softmax(tl, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        acc = (tl.argmax(-1) == tgt).float()
        top5 = (tl.topk(5, -1).indices == tgt.unsqueeze(-1)).any(-1).float()
        rank = (tl > tl.gather(-1, tgt.unsqueeze(-1))).sum(-1).float() + 1
        return nll, acc, top5, rank

    last = 1 + (n_rep - 1) * S
    nll1, acc1, _, _ = score(logits, x, 1)
    nllL, accL, top5L, rankL = score(logits, x, last)
    nllF, accF, top5F, rankF = score(logits_f, xf, last)
    out = {"seg_len": S, "n_rep": n_rep, "dist": dist,
           "loss_first": float(nll1.mean()), "loss_last": float(nllL.mean()), "loss_last_fresh": float(nllF.mean()),
           "copy_gain": float(nllF.mean() - nllL.mean()),
           "acc_last": float(accL.mean()), "acc_last_fresh": float(accF.mean()),
           "top5_last": float(top5L.mean()), "top5_last_fresh": float(top5F.mean()),
           "median_rank_last": float(rankL.median()), "median_rank_last_fresh": float(rankF.median()),
           "acc_last_by_quarter": [float(c.mean()) for c in accL.chunk(4, dim=1)]}
    if want_grid:
        q = torch.arange(last, last + S - 1, device=device)
        k = q - S + 1
        out["grid"] = torch.stack([cache[f"attn_pattern.{l}"][:, :, q, k].mean(dim=(0, 2)).cpu() for l in range(model.config.n_layer)])
    return out


@torch.no_grad()
def prev_token_grid(model, device, n=64, S=64, seed=42):
    g = torch.Generator().manual_seed(seed)
    seg = torch.randint(10, model.config.vocab_size, (n, S), generator=g).to(device)
    cache = {}
    run(model, seg, cache=cache)
    q = torch.arange(1, S, device=device)
    return torch.stack([cache[f"attn_pattern.{l}"][:, :, q, q - 1].mean(dim=(0, 2)).cpu() for l in range(model.config.n_layer)])


def rnd(d, n=4):
    if isinstance(d, dict):
        return {k: rnd(v, n) for k, v in d.items()}
    if isinstance(d, list):
        return [rnd(v, n) for v in d]
    if isinstance(d, float):
        return round(d, n)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=REPO / "runs/tinylm-25m-diloco")
    ap.add_argument("--config", type=Path, default=REPO / "configs/tinylm_25m_diloco.yaml")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=REPO / "results/track2/followups.json")
    ap.add_argument("--n-random-heads", type=int, default=8)
    ap.add_argument("--sweep-tokens", type=float, nargs="*", default=None,
                    help="random-copy sweep at the checkpoints nearest these token counts (default: DiLoCo rounds 20/30/40/55)")
    args = ap.parse_args()
    data_dir = args.data_dir or (args.run_dir / "data/artifacts_multidomain")
    device = torch.device(args.device)
    cfg = ModelConfig(**yaml.safe_load(open(args.config))["model"])
    ckpts = list_track2_checkpoints(args.run_dir)
    final = ckpts[-1]
    print("final checkpoint:", final.name, flush=True)
    model = load_model(cfg, final, device)

    segs = {d: sample_natural_segments(data_dir / f, 100, 128, seed=0) for d, f in DOMAINS.items()}
    vb = {d: load_val_batches(data_dir / f, cfg.seq_len, 8, 8) for d, f in DOMAINS.items()}
    # unigram pool: real-text tokens from all domains
    pool = torch.cat([torch.from_numpy(np.asarray(np.memmap(data_dir / f, dtype=np.uint16, mode="r")[:200_000], dtype=np.int64))
                      for f in DOMAINS.values()])

    # ---- head means over natural text (all domains) ----
    mean_inputs = [x for d in DOMAINS for x, _ in vb[d][:4]]
    means = head_means(model, mean_inputs, device)

    # ---- pick heads ----
    base_nat = {d: natural_probe(model, segs[d], device, want_grid=True) for d in DOMAINS}
    nat_grid = torch.stack([base_nat[d].pop("ind_grid") for d in DOMAINS]).mean(0)
    pt_grid = prev_token_grid(model, device)
    H = cfg.n_head
    flat = [(int(i) // H, int(i) % H) for i in nat_grid.view(-1).argsort(descending=True)]
    top_ind = flat[:3]
    pt_flat = [(int(i) // H, int(i) % H) for i in pt_grid.view(-1).argsort(descending=True)]
    top_pt = pt_flat[:2]
    rng = random.Random(0)
    excluded = set(flat[:5]) | set(pt_flat[:5])
    others = [(l, h) for l in range(cfg.n_layer) for h in range(H) if (l, h) not in excluded]
    rand_heads = rng.sample(others, args.n_random_heads)
    name = lambda lh: f"L{lh[0]}H{lh[1]}"
    print("top natural induction heads:", [(name(h), round(float(nat_grid[h]), 3)) for h in flat[:5]], flush=True)
    print("top prev-token heads:", [(name(h), round(float(pt_grid[h]), 3)) for h in pt_flat[:5]], flush=True)

    conditions = {"none": []}
    conditions[f"induction_top1 ({name(top_ind[0])})"] = [top_ind[0]]
    conditions[f"induction_top3 ({','.join(map(name, top_ind))})"] = top_ind
    conditions[f"prev_token_top1 ({name(top_pt[0])})"] = [top_pt[0]]
    conditions[f"prev_token_top2 ({','.join(map(name, top_pt))})"] = top_pt
    for rh in rand_heads:
        conditions[f"random {name(rh)}"] = [rh]
    conditions[f"random_x3 ({','.join(map(name, rand_heads[:3]))})"] = rand_heads[:3]

    ablation = {}
    for cname, heads in conditions.items():
        hooks = make_hooks(heads, means)
        nat = base_nat if not heads else {d: natural_probe(model, segs[d], device, hooks=hooks) for d in DOMAINS}
        row = {
            "heads": [name(h) for h in heads],
            "natural": {d: {k: nat[d][k] for k in ("order_gain", "copy_gain", "loss_repeat", "acc_repeat")} for d in DOMAINS},
            "val_loss": {d: domain_loss(model, vb[d], device, hooks) for d in DOMAINS},
            "random_copy_64": repeat_probe(model, device, 64, hooks=hooks),
        }
        ablation[cname] = row
        print(f"{cname:45s} order_gain " + " ".join(f"{d}={row['natural'][d]['order_gain']:.3f}" for d in DOMAINS)
              + " | val " + " ".join(f"{d}={row['val_loss'][d]:.3f}" for d in DOMAINS)
              + f" | rand64 copy_gain={row['random_copy_64']['copy_gain']:.3f}", flush=True)

    # ---- random-token copying vs length, distribution, repeats; across checkpoints ----
    sweep = []
    if args.sweep_tokens:
        pick = sorted({min(ckpts, key=lambda c: abs(parse_round_and_tokens(c)[1] - t)) for t in args.sweep_tokens},
                      key=parse_round_and_tokens)
    else:
        pick = [c for c in ckpts if parse_round_and_tokens(c)[0] in (20, 30, 40, 55)]
    for c in pick:
        r_id, toks = parse_round_and_tokens(c)
        m = model if c == final else load_model(cfg, c, device)
        for dist in ("uniform", "unigram"):
            for S in (8, 16, 32, 64, 127):
                for n_rep in ((2, 3) if S <= 64 else (2,)):
                    res = repeat_probe(m, device, S, n_rep=n_rep, dist=dist, unigram=pool, want_grid=True)
                    res.update(round=r_id, tokens=toks)
                    sweep.append(res)
                    if c == final or S == 32:
                        print(f"R{r_id:02d} {dist:7s} S={S:3d} rep={n_rep} copy_gain={res['copy_gain']:.3f} "
                              f"acc_last={res['acc_last']:.3f}/{res['acc_last_fresh']:.3f} top5={res['top5_last']:.3f} rank={res['median_rank_last']:.0f}/{res['median_rank_last_fresh']:.0f} ind={res['max_induction']:.3f} ({res['top_induction_head']})",
                              flush=True)
        if m is not model:
            del m
            torch.cuda.empty_cache()

    out = {
        "checkpoint": final.name,
        "top_natural_induction_heads": [[name(h), float(nat_grid[h])] for h in flat[:5]],
        "top_prev_token_heads": [[name(h), float(pt_grid[h])] for h in pt_flat[:5]],
        "ablation_method": "mean-ablation of attn_z per head (mean over B,T of 96 natural-text sequences, all 3 domains)",
        "ablation": ablation,
        "random_copy_sweep": sweep,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rnd(out), indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
