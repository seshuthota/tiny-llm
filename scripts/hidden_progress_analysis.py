"""Hidden progress during the state-tracking plateau (Track 3B, fresh data, 4 layers, 6 ops).

Val accuracy sits at ~0.25 for thousands of steps before the escape. This script asks whether the
model is still improving underneath, using the dense checkpoints written by
`run_track3_fresh_data.py --save-every 250`.

Per checkpoint:
  1. Output metrics on the val set (seed+10_000, the training run's own val set): answer loss,
     p(correct), probability mass on "live" values (values some variable currently holds),
     p(correct) / live mass, agreement with a naive shortcut ("last value literally SET to the queried
     variable name", ignoring SWAP/INC), and accuracy / loss by dependency depth.
  2. Linear probes for the full variable state (4 vars x 16 values) in the residual stream, at the
     SEP after op k (k = 0, 2, 4, 6) and at the final (query) position, after the embedding and after
     each block. Trained on 4000 fresh examples, tested on 2000 others. Accuracy is reported overall
     and on the "hard" subset where the true value differs from the naive shortcut, i.e. where the
     value can only be known by tracking SWAP/INC.
  3. Representation and weight change: linear CKA of the final-position residual with the last
     checkpoint, distance of the weights from init and from the last checkpoint.
  4. Attention from the query position to tokens naming the queried variable (best head per layer).

Usage: PYTHONPATH=. .venv-gpu/bin/python scripts/hidden_progress_analysis.py --seed 43
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from data.synthetic_tasks import StateTrackingDataset
from model.config import ModelConfig
from model.transformer import TinyLM
from scripts.run_track3_depth_sweep import dependency_depths

N_VARS, N_VALS, N_OPS = 4, 16, 6
PROBE_KS = [0, 2, 4, 6]  # op index after which the state is probed (0 = after the initial SETs)


def trace(ds: StateTrackingDataset):
    """True state after each op (N, N_OPS+1, N_VARS), the naive shortcut state (same shape), and whether
    each variable has taken part in a SWAP since it was last SET (same shape)."""
    v = ds.vocab
    states, naive, swapped = [], [], []
    for row in ds.inputs.tolist():
        st = [row[4 * i + 2] for i in range(N_VARS)]
        nv = list(st)
        sw = [False] * N_VARS
        s_hist, n_hist, w_hist = [list(st)], [list(nv)], [list(sw)]
        for g in range(N_OPS):
            op, a, b, _ = row[4 * N_VARS + 4 * g: 4 * N_VARS + 4 * g + 4]
            if op == v.OP_SWAP:
                i, j = a - N_VALS, b - N_VALS
                st[i], st[j] = st[j], st[i]
                sw[i] = sw[j] = True
            elif op == v.OP_INC:
                st[a - N_VALS] = (st[a - N_VALS] + 1) % N_VALS
            elif op == v.OP_SET:
                st[a - N_VALS] = b
                nv[a - N_VALS] = b
                sw[a - N_VALS] = False
            s_hist.append(list(st))
            n_hist.append(list(nv))
            w_hist.append(list(sw))
        states.append(s_hist)
        naive.append(n_hist)
        swapped.append(w_hist)
    return torch.tensor(states), torch.tensor(naive), torch.tensor(swapped)


def load_model(path: Path, mcfg: dict, dev) -> TinyLM:
    m = TinyLM(ModelConfig.from_dict(mcfg)).to(dev)
    m.load_state_dict(load_file(str(path)))
    return m.eval()


@torch.no_grad()
def run_cache(model: TinyLM, x: torch.Tensor, dev, bs: int = 1000):
    logits, feats, attn = [], {}, {}
    for i in range(0, len(x), bs):
        cache: dict = {}
        lg, _ = model(x[i:i + bs].to(dev), cache=cache)
        logits.append(lg[:, -1].float())
        for k, t in cache.items():
            if k.startswith("resid_pre.0") or k.startswith("resid_post.") or k == "resid_final":
                feats.setdefault(k, []).append(t.float().cpu())
            elif k.startswith("attn_pattern."):
                attn.setdefault(k, []).append(t[:, :, -1].float().cpu())  # (B, H, T) from the last position
    return (torch.cat(logits), {k: torch.cat(v) for k, v in feats.items()},
            {k: torch.cat(v) for k, v in attn.items()})


def train_probes(Xtr, Ytr, Xte, steps=300, lr=1e-2, wd=1e-4):
    """Batched linear probes. X: (P, N, d); Y: (P, N, N_VARS). Returns test predictions (P, N_te, N_VARS)."""
    mu, sd = Xtr.mean(1, keepdim=True), Xtr.std(1, keepdim=True) + 1e-5
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    P, _, d = Xtr.shape
    W = torch.zeros(P, d, N_VARS * N_VALS, device=Xtr.device, requires_grad=True)
    b = torch.zeros(P, 1, N_VARS * N_VALS, device=Xtr.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd)
    with torch.enable_grad():
        for _ in range(steps):
            out = (torch.bmm(Xtr, W) + b).view(P, -1, N_VARS, N_VALS)
            loss = F.cross_entropy(out.reshape(-1, N_VALS), Ytr.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return (torch.bmm(Xte, W) + b).view(P, -1, N_VARS, N_VALS).argmax(-1)


def linear_cka(A: torch.Tensor, B: torch.Tensor) -> float:
    A, B = A - A.mean(0), B - B.mean(0)
    num = (A.T @ B).norm() ** 2
    return float(num / ((A.T @ A).norm() * (B.T @ B).norm()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckdir = Path(args.ckpt_dir or f"checkpoints_track3/hidden_progress_s{args.seed}")
    out_path = Path(args.out or f"results_track3/hidden_progress/analysis_s{args.seed}.json")
    mcfg = json.loads((ckdir / "model_config.json").read_text())
    ckpts = sorted(ckdir.glob("step_*.safetensors"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))

    val = StateTrackingDataset(n_samples=4000, n_vars=N_VARS, n_vals=N_VALS, n_ops=N_OPS, seed=args.seed + 10_000)
    vdepth = torch.tensor(dependency_depths(val, N_VARS))
    vstate, vnaive, _ = trace(val)
    q = val.inputs[:, -1] - N_VALS
    ar = torch.arange(len(val))
    live = torch.zeros(len(val), N_VALS, dtype=torch.bool)
    live[ar.unsqueeze(1), vstate[:, -1]] = True
    naive_ans = vnaive[ar, -1, q]
    qvar_tok = (val.inputs == val.inputs[:, -1:])  # positions holding the queried variable's name
    qvar_tok[:, -1] = False

    pr = StateTrackingDataset(n_samples=6000, n_vars=N_VARS, n_vals=N_VALS, n_ops=N_OPS, seed=777_000 + args.seed)
    pstate, pnaive, pswap = trace(pr)
    tr, te = slice(0, 4000), slice(4000, 6000)
    sep_pos = [4 * N_VARS - 1 + 4 * k for k in PROBE_KS]
    pos_list = [(f"sep{k}", p, k) for k, p in zip(PROBE_KS, sep_pos)] + [("query", pr.inputs.shape[1] - 1, N_OPS)]
    layer_keys = ["resid_pre.0"] + [f"resid_post.{i}" for i in range(mcfg["n_layer"])]

    final_model = load_model(ckpts[-1], mcfg, dev)
    _, final_feats, _ = run_cache(final_model, val.inputs, dev)
    final_rep = final_feats["resid_final"][:, -1]
    final_vec = torch.cat([p.flatten() for p in final_model.state_dict().values()]).float()
    init_vec = None

    rows = []
    for path in ckpts:
        step = int(re.findall(r"\d+", path.name)[0])
        model = load_model(path, mcfg, dev)
        vec = torch.cat([p.flatten() for p in model.state_dict().values()]).float()
        if init_vec is None:
            init_vec = vec
        logits, feats, attn = run_cache(model, val.inputs, dev)
        y = val.targets.to(dev)
        lp = logits.log_softmax(-1)
        p = lp.exp().cpu()
        nll = (-lp[torch.arange(len(y)), y]).cpu()
        pred = logits.argmax(-1).cpu()
        pc = p[ar, val.targets]
        live_mass = (p[:, :N_VALS] * live).sum(-1)
        pred_live = (pred < N_VALS) & live[ar, pred.clamp(max=N_VALS - 1)]
        rec = {
            "step": step,
            "val_acc": round(float((pred == val.targets).float().mean()), 4),
            "val_loss": round(float(nll.mean()), 4),
            "p_correct": round(float(pc.mean()), 4),
            "live_mass": round(float(live_mass.mean()), 4),
            "p_correct_over_live": round(float((pc / live_mass.clamp_min(1e-9)).mean()), 4),
            "pred_is_live": round(float(pred_live.float().mean()), 4),
            "agree_naive": round(float((pred == naive_ans).float().mean()), 4),
            "acc_when_naive_right": round(float((pred == val.targets)[naive_ans == val.targets].float().mean()), 4),
            "acc_when_naive_wrong": round(float((pred == val.targets)[naive_ans != val.targets].float().mean()), 4),
            "by_depth": {str(d): {"acc": round(float((pred == val.targets)[vdepth == d].float().mean()), 4),
                                  "loss": round(float(nll[vdepth == d].mean()), 4)}
                         for d in range(0, 6) if int((vdepth == d).sum()) >= 20},
            "cka_final_vs_last_ckpt": round(linear_cka(feats["resid_final"][:, -1], final_rep), 4),
            "w_dist_from_init": round(float((vec - init_vec).norm()), 3),
            "w_dist_to_last": round(float((vec - final_vec).norm()), 3),
            "w_norm": round(float(vec.norm()), 3),
        }
        qt = qvar_tok.float()
        rec["attn_to_query_var"] = {
            k.split(".")[1]: round(float(((a * qt.unsqueeze(1)).sum(-1)).mean(0).max()), 4)
            for k, a in sorted(attn.items())
        }

        _, pfeats, _ = run_cache(model, pr.inputs, dev)
        X = torch.stack([pfeats[lk][:, pos] for lk in layer_keys for _, pos, _ in pos_list]).to(dev)
        del pfeats
        Y = torch.stack([pstate[:, k] for _ in layer_keys for _, _, k in pos_list]).to(dev)
        H = torch.stack([(pstate[:, k] != pnaive[:, k]) for _ in layer_keys for _, _, k in pos_list]).to(dev)
        SW = torch.stack([pswap[:, k] for _ in layer_keys for _, _, k in pos_list]).to(dev)
        preds = train_probes(X[:, tr], Y[:, tr], X[:, te])
        corr = preds == Y[:, te]
        hard = H[:, te]
        swp = SW[:, te]
        probes = {}
        i = 0
        for lk in layer_keys:
            for name, _, _ in pos_list:
                c, h, w = corr[i], hard[i], swp[i]
                hs, hi = h & w, h & ~w  # hard because of a SWAP / hard only because of INC

                def acc(m):
                    return round(float(c[m].float().mean()), 4) if m.any() else None
                probes[f"{lk}|{name}"] = {"acc": acc(torch.ones_like(c)), "acc_easy": acc(~h), "acc_hard": acc(h),
                                         "acc_hard_swap": acc(hs), "acc_hard_inc": acc(hi),
                                         "n_hard": int(h.sum()), "n_hard_swap": int(hs.sum())}
                i += 1
        rec["probes"] = probes
        rows.append(rec)
        best = max(v["acc_hard"] or 0 for k, v in probes.items() if k.endswith("|query"))
        print(f"step {step:6d} | acc {rec['val_acc']:.3f} loss {rec['val_loss']:.3f} p/live "
              f"{rec['p_correct_over_live']:.3f} naive {rec['agree_naive']:.3f} | probe(query, hard) {best:.3f} "
              f"| cka {rec['cka_final_vs_last_ckpt']:.3f}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"seed": args.seed, "probe_ks": PROBE_KS, "layers": layer_keys,
                                    "rows": rows}, indent=1))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
