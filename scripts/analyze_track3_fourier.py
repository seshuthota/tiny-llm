"""Track 3 / Workstream 1.2: Fourier structure of the mod-97 grokking model, plus causal frequency ablations.

1. DFT power spectrum (k = 1..48) of the number-token embeddings tok_emb.weight[:97] at every checkpoint.
2. The key frequencies k* at the final checkpoint, and each one's energy over training vs val accuracy.
3. Causal ablations on the final checkpoint, projecting the embedding onto the real Fourier basis over Z_97:
     * remove the key frequencies (cos+sin components), keep all others
     * keep ONLY the key frequencies (+ the DC component)
     * control: remove an equal number of random non-key frequencies (20 draws)
   The model ties input and output embeddings, so each ablation is run two ways:
     * "input_only": lm_head is untied (kept at the original weights), only the input embedding is edited
     * "tied":       both the input embedding and the unembedding are edited

Usage: PYTHONPATH=. .venv/bin/python scripts/analyze_track3_fourier.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from safetensors.torch import load_file

from data.synthetic_tasks import ModularAdditionDataset
from model.config import ModelConfig
from model.transformer import TinyLM

CFG = Path("configs/track3_grokking_mod97.yaml")
CKPT_DIR = Path("checkpoints_track3/grokking_mod97")
METRICS = Path("results_track3/grokking_mod97/metrics.jsonl")
OUT_JSON = Path("results_track3/fourier_ablation.json")
OUT_FIG = Path("results/figures/track3_fourier_spectrum.png")


def load_model(cfg: dict, path: Path, vocab: int) -> TinyLM:
    m = TinyLM(ModelConfig.from_dict(dict(cfg["model"], vocab_size=vocab)))
    sd = load_file(str(path))
    if "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    m.load_state_dict(sd)
    return m.eval()


def fourier_basis(p: int) -> tuple[torch.Tensor, list[list[int]]]:
    """Orthonormal real Fourier basis over Z_p: rows [1, cos k, sin k for k=1..(p-1)/2]; groups[k] -> row ids."""
    x = torch.arange(p, dtype=torch.float64)
    rows, groups = [torch.ones(p, dtype=torch.float64)], [[0]]
    for k in range(1, (p - 1) // 2 + 1):
        rows += [torch.cos(2 * torch.pi * k * x / p), torch.sin(2 * torch.pi * k * x / p)]
        groups.append([len(rows) - 2, len(rows) - 1])
    B = torch.stack(rows)
    B = B / B.norm(dim=1, keepdim=True)
    return B, groups  # B: (p, p), orthonormal


def spectrum(emb: torch.Tensor, B: torch.Tensor, groups: list[list[int]]) -> list[float]:
    """Power per frequency k = 1..(p-1)/2 (DC excluded), normalized to sum 1."""
    c = B @ emb.detach().double()  # (p, d)
    power = [float((c[g] ** 2).sum()) for g in groups[1:]]
    tot = sum(power)
    return [v / tot for v in power]


@torch.no_grad()
def accuracy(model: TinyLM, ds: ModularAdditionDataset) -> float:
    logits, _ = model(ds.inputs)
    return float((logits[:, -1].argmax(-1) == ds.targets).float().mean())


@torch.no_grad()
def ablated_accuracy(model: TinyLM, ds, B, groups, keep_freqs: set[int], p: int, tied: bool) -> float:
    m = TinyLM(model.config)
    m.load_state_dict(model.state_dict())
    m.eval()
    emb = m.tok_emb.weight.data
    keep_rows = [r for k in sorted(keep_freqs | {0}) for r in groups[k]]  # always keep DC
    P = B[keep_rows].T @ B[keep_rows]  # projector onto kept subspace, (p, p)
    new_num = (P @ emb[:p].double()).float()
    if not tied:
        m.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    emb[:p] = new_num  # if tied, lm_head shares this tensor and is edited too
    return accuracy(m, ds)


def main() -> None:
    cfg = yaml.safe_load(CFG.read_text())
    p = int(cfg["task"]["p"])
    seed = int(cfg["experiment"]["seed"])
    tf = float(cfg["task"]["train_frac"])
    val_ds = ModularAdditionDataset(p=p, train_frac=tf, split="val", seed=seed)
    train_ds = ModularAdditionDataset(p=p, train_frac=tf, split="train", seed=seed)
    vocab = val_ds.vocab.vocab_size
    B, groups = fourier_basis(p)
    K = (p - 1) // 2

    ckpts = sorted(CKPT_DIR.glob("step_*.safetensors"))
    final_path = ckpts[-1]
    traj = []
    for ck in ckpts:
        m = load_model(cfg, ck, vocab)
        traj.append({"step": int(ck.stem.split("_")[1]), "spectrum": spectrum(m.tok_emb.weight[:p], B, groups),
                     "val_acc": accuracy(m, val_ds), "train_acc": accuracy(m, train_ds)})
    final = load_model(cfg, final_path, vocab)
    fs = traj[-1]["spectrum"]
    order = sorted(range(1, K + 1), key=lambda k: -fs[k - 1])
    # key frequencies: smallest set holding >= 80% of power, capped at 8; also report the fixed top-5
    cum, key = 0.0, []
    for k in order:
        key.append(k)
        cum += fs[k - 1]
        if cum >= 0.8 or len(key) == 8:
            break
    top5 = order[:5]
    all_k = set(range(1, K + 1))

    base_acc = accuracy(final, val_ds)
    abl = {"baseline_val_acc": base_acc}
    rng = random.Random(0)
    for label, freqs in (("top5", top5), ("key80", key)):
        fset = set(freqs)
        for tied in (False, True):
            mode = "tied" if tied else "input_only"
            rand = []
            for _ in range(20):
                r = set(rng.sample(sorted(all_k - fset), len(fset)))
                rand.append(ablated_accuracy(final, val_ds, B, groups, all_k - r, p, tied))
            abl[f"{label}_{mode}"] = {
                "freqs": sorted(fset),
                "power_frac": round(sum(fs[k - 1] for k in fset), 4),
                "remove_key_val_acc": ablated_accuracy(final, val_ds, B, groups, all_k - fset, p, tied),
                "keep_only_key_val_acc": ablated_accuracy(final, val_ds, B, groups, fset, p, tied),
                "remove_random_val_acc_mean": sum(rand) / len(rand),
                "remove_random_val_acc_min": min(rand),
            }

    out = {"checkpoint": final_path.name, "p": p, "top5_freqs": top5, "key_freqs_80pct": key,
           "final_spectrum": fs, "trajectory": traj, "ablations": abl}
    OUT_JSON.write_text(json.dumps(out, indent=1))

    # ---- figure ----
    metrics = [json.loads(l) for l in METRICS.read_text().splitlines() if l.strip()]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    sel = [t for t in traj if t["step"] in {1, 500, 1000, 2000, traj[-1]["step"]}]
    for t in sel:
        ax[0].plot(range(1, K + 1), t["spectrum"], label=f"step {t['step']}", linewidth=1.6)
    ax[0].set(title="Embedding power spectrum over Z_97", xlabel="frequency k", ylabel="fraction of power")
    ax[0].legend(fontsize=8)
    steps = [t["step"] for t in traj]
    for k in key:
        ax[1].plot(steps, [t["spectrum"][k - 1] for t in traj], marker="o", label=f"k={k}")
    ax2 = ax[1].twinx()
    ax2.plot([r["step"] for r in metrics], [r["val_acc"] for r in metrics], color="black", alpha=0.35, label="val acc")
    ax2.set_ylabel("val acc")
    ax[1].set(title="Key-frequency power vs grokking", xlabel="step", ylabel="fraction of power", xscale="symlog")
    ax[1].legend(fontsize=8, loc="upper left")
    names = ["baseline", "remove key", "keep only key", "remove random"]
    a_in, a_t = abl["key80_input_only"], abl["key80_tied"]
    vals_in = [base_acc, a_in["remove_key_val_acc"], a_in["keep_only_key_val_acc"], a_in["remove_random_val_acc_mean"]]
    vals_t = [base_acc, a_t["remove_key_val_acc"], a_t["keep_only_key_val_acc"], a_t["remove_random_val_acc_mean"]]
    x = range(len(names))
    ax[2].bar([i - 0.2 for i in x], vals_in, width=0.4, label="input embedding only")
    ax[2].bar([i + 0.2 for i in x], vals_t, width=0.4, label="input + tied unembedding")
    ax[2].set_xticks(list(x), names, fontsize=9)
    ax[2].set(title=f"Frequency ablation ({len(key)} key freqs)", ylabel="val acc", ylim=(0, 1.05))
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=130)

    print(f"final ckpt {final_path.name}: val_acc={base_acc:.4f}; top5={top5}; key80={key} "
          f"(power {sum(fs[k-1] for k in key):.3f})")
    for t in traj:
        print(f"  step {t['step']:6d} tr={t['train_acc']:.3f} va={t['val_acc']:.3f} key power="
              f"{sum(t['spectrum'][k-1] for k in key):.3f}")
    for k, v in abl.items():
        print(" ", k, v)


if __name__ == "__main__":
    main()
