"""EXTENSION_PLAN Exp D.3 (local, $0): causal check of the best-explained Track 2 neurons.

For the 20 neurons with the highest same_token detection accuracy in D.2 (unfilled same_token sets first; ties
broken by same_domain accuracy), on the Track 2 final checkpoint:
  * promoted tokens: direct logit attribution of the neuron's output direction, fc_out[:, j] scaled by the final
    RMSNorm gain, through lm_head (approximate: ignores the norm's input-dependent scale). Top 5 tokens.
  * active contexts: the neuron's 15 explain (split B) + 5 held-out top (split C) positions from
    results/track4/hard/neuron_contexts_hard.json.
  * intervention: mean-ablation of mlp_post.{l}[:, :, j] at every position (mean over natural text, all domains).
  * metrics at each active position t (the prediction made at t):
      d_promoted = drop in mean log-prob of the 5 promoted tokens (clean - ablated)
      d_nll      = rise in NLL of the actual next token (ablated - clean)
  * control: 20 random neurons of the same layer (excluding the 160 studied), each mean-ablated on the same
    contexts, scored with the TARGET neuron's promoted tokens. p = fraction of controls with an effect >= the
    target's. Bootstrap 95% CI over contexts.

Usage: PYTHONPATH=. .venv-gpu/bin/python scripts/track4_causal_neurons.py
Output: results/track4/causal_neuron_verification.json
"""
from __future__ import annotations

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
from scripts.eval_track2 import list_track2_checkpoints, load_model  # noqa: E402

DOMS = {"cosmopedia": "val_cosmopedia.bin", "fineweb": "val_fineweb.bin", "python": "val_python.bin"}
HARD = REPO / "results/track4/hard"
N_SEQ = 32


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda")
    run = REPO / "runs/tinylm-25m-diloco"
    data = run / "data/artifacts_multidomain"
    cfg = ModelConfig.from_dict(yaml.safe_load((REPO / "configs/tinylm_25m_diloco.yaml").read_text())["model"])
    m = load_model(cfg, list_track2_checkpoints(run)[-1], dev)
    T = cfg.seq_len

    def seqs(fname, start, n):
        arr = np.memmap(data / fname, dtype=np.uint16, mode="r")
        return torch.from_numpy(np.stack([np.asarray(arr[(start + i) * T:(start + i + 1) * T], dtype=np.int64)
                                          for i in range(n)]))

    Bx = torch.cat([seqs(f, 64, N_SEQ) for f in DOMS.values()])
    Cx = torch.cat([seqs(f, 128, N_SEQ) for f in DOMS.values()])
    Ax = torch.cat([seqs(f, 0, 16) for f in DOMS.values()])

    # per-neuron mean activations (all layers) over natural text
    means = {}
    for i in range(0, len(Ax), 16):
        cache: dict = {}
        hooks = {f"mlp_post.{l}": (lambda t, l=l: cache.__setitem__(l, t) or t) for l in range(cfg.n_layer)}
        m(Ax[i:i + 16].to(dev), hooks=hooks)
        for l, t in cache.items():
            means[l] = means.get(l, 0) + t.float().sum((0, 1))
    means = {l: v / (len(Ax) * T) for l, v in means.items()}

    labels = json.loads((HARD / "hard_autointerp.json").read_text())["neurons"]
    ctx = {n["id"]: n for n in json.loads((HARD / "neuron_contexts_hard.json").read_text())["neurons"]}
    ranked = sorted(labels, key=lambda r: (r["same_token_filled"] > 0, -r["acc_same_token"], -r["acc_same_domain"]))
    chosen = ranked[:20]
    studied = {(r["layer"], r["neuron"]) for r in labels}
    W_U = m.lm_head.weight.float()  # (V, d)
    g = m.ln_f.weight.float() if hasattr(m.ln_f, "weight") else torch.ones(cfg.d_model, device=dev)

    def ablated_logprobs(x, layer, js):
        def hook(t):
            t = t.clone()
            t[:, :, js] = means[layer][js].to(t.dtype)
            return t
        lg, _ = m(x, hooks={f"mlp_post.{layer}": hook})
        return lg.float().log_softmax(-1)

    rng = random.Random(0)
    out = []
    for r in chosen:
        l, j = r["layer"], r["neuron"]
        direction = m.blocks[l].mlp.fc_out.weight[:, j].float() * g
        promoted = (W_U @ direction).topk(5).indices
        c = ctx[r["id"]]
        pts = [("B", s["seq"], s["pos"]) for s in c["explain_contexts"]] + \
              [("C", s["seq"], s["pos"]) for s in c["holdout"]["random"]["items"] if s["label"] == 1]
        X = torch.stack([(Bx if sp == "B" else Cx)[b] for sp, b, _ in pts]).to(dev)
        P = torch.tensor([p for _, _, p in pts], device=dev)
        ar = torch.arange(len(pts), device=dev)
        nxt = X[ar, (P + 1).clamp(max=T - 1)]
        has_next = (P + 1) < T

        def effects(lp_abl, lp_clean):
            dprom = (lp_clean[ar, P][:, promoted].mean(-1) - lp_abl[ar, P][:, promoted].mean(-1))
            dnll = (lp_clean[ar, P, nxt] - lp_abl[ar, P, nxt])
            return dprom.cpu().numpy(), dnll[has_next].cpu().numpy()

        lg, _ = m(X)
        lp_clean = lg.float().log_softmax(-1)
        dprom, dnll = effects(ablated_logprobs(X, l, [j]), lp_clean)
        pool = [k for k in range(cfg.d_ff) if (l, k) not in studied]
        ctrl_prom, ctrl_nll = [], []
        for k in rng.sample(pool, 20):
            cp, cn = effects(ablated_logprobs(X, l, [k]), lp_clean)
            ctrl_prom.append(float(cp.mean()))
            ctrl_nll.append(float(cn.mean()))
        bs = np.random.default_rng(0).choice(dprom, (2000, len(dprom))).mean(1)
        rec = {"id": r["id"], "kind": r["kind"], "explanation": r["explanation"],
               "acc_same_token": r["acc_same_token"], "acc_same_domain": r["acc_same_domain"],
               "same_token_filled": r["same_token_filled"],
               "promoted_tokens": [int(t) for t in promoted], "n_contexts": len(pts),
               "d_logp_promoted": round(float(dprom.mean()), 4),
               "d_logp_promoted_ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
               "control_d_logp_promoted_mean": round(float(np.mean(ctrl_prom)), 4),
               "control_d_logp_promoted_max": round(float(np.max(ctrl_prom)), 4),
               "p_vs_random_neurons": round(float(np.mean([c_ >= dprom.mean() for c_ in ctrl_prom])), 3),
               "d_nll_next": round(float(dnll.mean()), 4),
               "control_d_nll_next_mean": round(float(np.mean(ctrl_nll)), 4)}
        out.append(rec)
        print(f"{r['id']:9s} {r['kind']:7s} dlogp(promoted)={rec['d_logp_promoted']:+.3f} "
              f"[{rec['d_logp_promoted_ci95'][0]:+.3f},{rec['d_logp_promoted_ci95'][1]:+.3f}] "
              f"ctrl={rec['control_d_logp_promoted_mean']:+.3f} (max {rec['control_d_logp_promoted_max']:+.3f}) "
              f"p={rec['p_vs_random_neurons']:.2f} | dNLL={rec['d_nll_next']:+.3f} ctrl={rec['control_d_nll_next_mean']:+.3f}",
              flush=True)
    summ = {"n": len(out), "frac_p_le_0.05": round(float(np.mean([o["p_vs_random_neurons"] <= 0.05 for o in out])), 3),
            "median_d_logp_promoted": round(float(np.median([o["d_logp_promoted"] for o in out])), 4),
            "median_control": round(float(np.median([o["control_d_logp_promoted_mean"] for o in out])), 4)}
    (REPO / "results/track4/causal_neuron_verification.json").write_text(
        json.dumps({"method": __doc__.split("Usage")[0].strip(), "summary": summ, "neurons": out}, indent=1))
    print(summ)


if __name__ == "__main__":
    main()
