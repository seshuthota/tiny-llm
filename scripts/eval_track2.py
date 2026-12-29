"""Full evaluation & mechanistic interpretability suite for Track 2 (24M 3-Domain DiLoCo).

Evaluates all developmental checkpoints (`round_XXXX_tokens_XXXXXXXXXX.safetensors`) on:
  1. Per-domain validation loss & perplexity (`val_cosmopedia.bin`, `val_fineweb.bin`, `val_python.bin`)
  2. Developmental synthetic `[seg][seg]` induction-head & previous-token probe (random tokens), plus the
     natural-text repeated-segment probe per domain (order-dependent copying in nats + induction attention),
     identical in method to the Track 1 follow-up (`scripts/followup_copying.py`)
  3. Code-vs-Prose mechanistic modularity (final checkpoint):
     - Per-layer MLP neuron domain selectivity (Cohen's d on Python vs Prose)
     - Attention head entropy & locality shift (Python vs Prose)
  4. Sample greedy/top-p generations across Python, Cosmopedia, and FineWeb prompts

Usage:
  .venv/bin/python scripts/eval_track2.py \
      --run-dir runs/tinylm-25m-diloco \
      --config configs/tinylm_25m_diloco.yaml \
      --data-dir data/artifacts_multidomain \
      --out-dir results/track2
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer

from model.config import ModelConfig
from model.transformer import TinyLM

DOMAIN_FILES = {
    "cosmopedia": "val_cosmopedia.bin",
    "fineweb": "val_fineweb.bin",
    "python": "val_python.bin",
}

SAMPLE_PROMPTS = {
    "python": "def fibonacci(n: int) -> list[int]:\n    \"\"\"Return the first n Fibonacci numbers.\"\"\"\n",
    "cosmopedia": "In physics, Newton's second law of motion states that",
    "fineweb": "The history of the printing press began in the 15th century when",
}


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def parse_round_and_tokens(path: Path) -> tuple[int, int]:
    mr = re.search(r"round_(\d+)", path.name)
    mt = re.search(r"tokens_(\d+)", path.name)
    return (int(mr.group(1)) if mr else 0, int(mt.group(1)) if mt else 0)


def list_track2_checkpoints(run_dir: Path) -> list[Path]:
    candidates = [
        run_dir / "checkpoints_25m" / "developmental",
        run_dir / "checkpoints" / "developmental",
        run_dir / "developmental",
        run_dir,
    ]
    for d in candidates:
        if d.exists():
            ckpts = sorted(d.glob("round_*_tokens_*.safetensors"), key=parse_round_and_tokens)
            if ckpts:
                return ckpts
    return sorted(run_dir.glob("**/round_*_tokens_*.safetensors"), key=parse_round_and_tokens)


def load_model(cfg: ModelConfig, ckpt_path: Path, device: torch.device) -> TinyLM:
    model = TinyLM(cfg)
    sd = load_file(str(ckpt_path))
    if "lm_head.weight" not in sd and cfg.tie_embeddings:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model


def load_val_batches(
    bin_path: Path,
    seq_len: int,
    max_batches: int,
    batch_size: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n_tokens = len(arr)
    stride = seq_len + 1
    n_seqs = min((n_tokens - 1) // seq_len, max_batches * batch_size)
    if n_seqs <= 0:
        return []
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        xs, ys = [], []
        for idx in range(start, end):
            offset = idx * seq_len
            chunk = np.asarray(arr[offset : offset + stride], dtype=np.int64)
            if len(chunk) < stride:
                continue
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        if xs:
            batches.append((torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))))
    return batches


@torch.no_grad()
def eval_domain_loss(
    model: TinyLM,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[str, float]:
    total_loss = 0.0
    total_tokens = 0
    for x, y in batches:
        x = x.to(device)
        y = y.to(device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += y.numel()
    mean_loss = total_loss / max(total_tokens, 1)
    return {
        "loss": round(mean_loss, 4),
        "ppl": round(math.exp(min(mean_loss, 20.0)), 3),
        "tokens": total_tokens,
    }


@torch.no_grad()
def run_synthetic_induction_probe(
    model: TinyLM,
    device: torch.device,
    batch_size: int = 32,
    seg_len: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    seg = torch.randint(10, model.config.vocab_size, (batch_size, seg_len), generator=g)
    seq = torch.cat([seg, seg], dim=1).to(device)
    cache: dict[str, torch.Tensor] = {}
    logits, _ = model(seq, cache=cache)
    preds = logits[:, seg_len:-1].argmax(dim=-1).cpu()
    copy_acc = float((preds == seg[:, 1:]).float().mean().item())

    pos_q = torch.arange(seg_len, 2 * seg_len - 1, device=device)
    pos_k_ind = pos_q - seg_len + 1
    pos_k_pt = pos_q - 1

    ind_grid = torch.zeros(model.config.n_layer, model.config.n_head)
    pt_grid = torch.zeros(model.config.n_layer, model.config.n_head)
    for l in range(model.config.n_layer):
        attn = cache[f"attn_pattern.{l}"]
        ind_grid[l] = attn[:, :, pos_q, pos_k_ind].mean(dim=(0, 2)).cpu()
        pt_grid[l] = attn[:, :, pos_q, pos_k_pt].mean(dim=(0, 2)).cpu()

    max_ind_val, max_ind_idx = ind_grid.view(-1).max(0)
    il, ih = divmod(int(max_ind_idx.item()), model.config.n_head)
    max_pt_val, max_pt_idx = pt_grid.view(-1).max(0)
    pl, ph = divmod(int(max_pt_idx.item()), model.config.n_head)

    return {
        "copy_acc": round(copy_acc, 4),
        "max_induction": round(float(max_ind_val.item()), 4),
        "top_induction_head": f"L{il}H{ih}",
        "max_prev_token": round(float(max_pt_val.item()), 4),
        "top_prev_token_head": f"L{pl}H{ph}",
    }


@torch.no_grad()
def analyze_code_vs_prose_modularity(
    model: TinyLM,
    code_batches: list[tuple[torch.Tensor, torch.Tensor]],
    prose_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    max_batches: int = 8,
) -> dict[str, Any]:
    """Compute per-layer MLP neuron Cohen's d and attention entropy shift (Code vs Prose)."""
    n_layer = model.config.n_layer
    n_head = model.config.n_head
    d_ff = model.config.d_ff

    def _collect_stats(batches: list[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, Any]:
        mlp_sum = torch.zeros((n_layer, d_ff), dtype=torch.float64)
        mlp_sq = torch.zeros((n_layer, d_ff), dtype=torch.float64)
        mlp_n = 0
        ent_sum = torch.zeros((n_layer, n_head), dtype=torch.float64)
        ent_n = 0

        for x, _ in batches[:max_batches]:
            x = x.to(device)
            cache: dict[str, torch.Tensor] = {}
            model(x, cache=cache)
            B, T = x.shape
            mlp_n += B * T
            ent_n += B * T
            for l in range(n_layer):
                h = cache[f"mlp_post.{l}"].detach().float().cpu()  # (B, T, d_ff)
                flat = h.reshape(-1, d_ff).double()
                mlp_sum[l] += flat.sum(dim=0)
                mlp_sq[l] += (flat * flat).sum(dim=0)

                attn = cache[f"attn_pattern.{l}"].detach().float().cpu().clamp_min(1e-9)
                ent = -(attn * attn.log()).sum(dim=-1)  # (B, H, T)
                ent_sum[l] += ent.double().sum(dim=(0, 2))

        mean = mlp_sum / max(mlp_n, 1)
        var = (mlp_sq / max(mlp_n, 1) - mean * mean).clamp_min(0.0)
        mean_ent = ent_sum / max(ent_n, 1)
        return {"mean": mean, "var": var, "entropy": mean_ent}

    code_s = _collect_stats(code_batches)
    prose_s = _collect_stats(prose_batches)

    pooled_std = torch.sqrt(0.5 * (code_s["var"] + prose_s["var"]) + 1e-8)
    cohens_d = (code_s["mean"] - prose_s["mean"]) / pooled_std  # (n_layer, d_ff)

    per_layer: list[dict[str, Any]] = []
    all_neurons: list[tuple[float, int, int]] = []
    for l in range(n_layer):
        d_l = cohens_d[l]
        py_frac = float((d_l > 1.0).float().mean().item())
        pr_frac = float((d_l < -1.0).float().mean().item())
        per_layer.append({
            "layer": l,
            "python_specialist_frac": round(py_frac, 4),
            "prose_specialist_frac": round(pr_frac, 4),
            "mean_abs_cohens_d": round(float(d_l.abs().mean().item()), 4),
        })
        for j in range(d_ff):
            all_neurons.append((float(d_l[j].item()), l, j))

    all_neurons.sort(key=lambda t: t[0], reverse=True)
    top_python = [{"layer": l, "neuron": j, "cohens_d": round(v, 3)} for v, l, j in all_neurons[:10]]
    top_prose = [{"layer": l, "neuron": j, "cohens_d": round(v, 3)} for v, l, j in all_neurons[-10:][::-1]]

    ent_diff = (code_s["entropy"] - prose_s["entropy"]).tolist()
    return {
        "per_layer_mlp": per_layer,
        "top_python_neurons": top_python,
        "top_prose_neurons": top_prose,
        "attn_entropy_code": [[round(v, 4) for v in row] for row in code_s["entropy"].tolist()],
        "attn_entropy_prose": [[round(v, 4) for v in row] for row in prose_s["entropy"].tolist()],
        "attn_entropy_diff_code_minus_prose": [[round(v, 4) for v in row] for row in ent_diff],
    }


@torch.no_grad()
def generate_sample(
    model: TinyLM,
    tok: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
) -> str:
    g = torch.Generator(device=device).manual_seed(seed)
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        x_cond = x[:, -model.config.seq_len :]
        logits, _ = model(x_cond)
        next_logits = logits[0, -1, :] / max(temperature, 1e-5)
        probs = F.softmax(next_logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = cdf - sorted_probs > top_p
        sorted_probs[mask] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-8)
        choice = torch.multinomial(sorted_probs, num_samples=1, generator=g)
        next_id = sorted_idx[choice]
        x = torch.cat([x, next_id.view(1, 1)], dim=1)
    return tok.decode(x[0].tolist())


def sample_natural_segments(bin_path: Path, seg_len: int, n_segs: int, seed: int = 0) -> torch.Tensor:
    """Fixed, reproducible set of `n_segs` contiguous `seg_len`-token windows from a val .bin file."""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    if len(arr) < seg_len + 1:
        return torch.empty(0, seg_len, dtype=torch.long)
    rng = np.random.default_rng(seed)
    starts = rng.choice(len(arr) - seg_len, size=min(n_segs, len(arr) - seg_len), replace=False)
    return torch.from_numpy(np.stack([np.asarray(arr[s : s + seg_len], dtype=np.int64) for s in starts]))


@torch.no_grad()
def run_natural_text_induction_probe(
    model: TinyLM,
    segs: torch.Tensor,
    device: torch.device,
    seed: int = 0,
) -> dict[str, Any]:
    """Natural-text repeated-segment probe (same metric as Track 1 `scripts/followup_copying.py`).

    For each natural segment `seg` (N, S), the second copy of `seg` is scored after three prefixes:
      repeat: [EOS] seg seg           fresh: [EOS] other_seg seg      bag: [EOS] shuffle(seg) seg
    order_gain = loss(bag) - loss(repeat) is the nats of benefit that require token ORDER (induction-like);
    copy_gain = loss(fresh) - loss(repeat) also includes plain word priming. Induction attention is measured on
    the repeat condition: from position t in copy 2 to the token after the earlier occurrence (t - S + 1).
    """
    n, s = segs.shape
    eos_id = int(model.config.eos_token_id)
    g = torch.Generator().manual_seed(seed)
    shuf = torch.stack([segs[i][torch.randperm(s, generator=g)] for i in range(n)])
    other = segs.roll(1, dims=0)
    eos = torch.full((n, 1), eos_id, dtype=torch.long)
    conds = {
        "repeat": torch.cat([eos, segs, segs], 1),
        "bag": torch.cat([eos, shuf, segs], 1),
        "fresh": torch.cat([eos, other, segs], 1),
    }
    pred_pos = torch.arange(s + 1, 2 * s, device=device)
    out: dict[str, Any] = {"n_segments": n, "seg_len": s}
    chunk = 32  # chunked over segments: same result as one batch, bounded GPU memory
    for name, x_all in conds.items():
        nll_sum, acc_sum, cnt, grid_sum = 0.0, 0.0, 0, None
        for c0 in range(0, n, chunk):
            x = x_all[c0:c0 + chunk].to(device)
            cache: dict[str, torch.Tensor] | None = {} if name == "repeat" else None
            logits, _ = model(x, cache=cache)
            logits = logits[:, pred_pos].float()
            tgt = x[:, pred_pos + 1]
            nll = -torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            nll_sum += float(nll.sum())
            acc_sum += float((logits.argmax(-1) == tgt).float().sum())
            cnt += nll.numel()
            if cache is not None:
                q = torch.arange(s + 1, 2 * s + 1, device=device)
                k = q - s + 1
                g_ = torch.stack([cache[f"attn_pattern.{l}"][:, :, q, k].mean(dim=2).sum(0).cpu()
                                  for l in range(model.config.n_layer)])
                grid_sum = g_ if grid_sum is None else grid_sum + g_
            del cache, logits
        out[f"loss_{name}"] = round(nll_sum / cnt, 4)
        out[f"acc_{name}"] = round(acc_sum / cnt, 4)
        if grid_sum is not None:
            grid = grid_sum / n
            v, idx = grid.view(-1).max(0)
            l, h = divmod(int(idx.item()), model.config.n_head)
            out["max_induction"] = round(float(v.item()), 4)
            out["top_induction_head"] = f"L{l}H{h}"
    out["copy_gain"] = round(out["loss_fresh"] - out["loss_repeat"], 4)
    out["order_gain"] = round(out["loss_bag"] - out["loss_repeat"], 4)
    return out


# Track 1 TinyStories references (results/followups/natural_text_copying.json, final checkpoints)
TRACK1_NATURAL_ORDER_GAIN = {"baseline-9m": 0.17, "t1-18m-modern": 0.16, "t1-9m-modern": 0.06}


def plot_track2_figures(report: dict[str, Any], out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    dev = report["developmental"]
    xs = [r["tokens"] / 1e6 for r in dev]

    # 1. Per-domain scaling
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"cosmopedia": "#2563eb", "fineweb": "#16a34a", "python": "#ea580c"}
    for dom, col in colors.items():
        if dom not in dev[0]["domains"]:
            continue
        losses = [r["domains"][dom]["loss"] for r in dev]
        ppls = [r["domains"][dom]["ppl"] for r in dev]
        axes[0].plot(xs, losses, label=dom, color=col, marker="o", linewidth=2)
        axes[1].plot(xs, ppls, label=dom, color=col, marker="o", linewidth=2)
    axes[0].set_title("Per-Domain Validation Loss")
    axes[0].set_xlabel("Tokens Seen (M)")
    axes[0].set_ylabel("Cross-Entropy Loss (nats)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Per-Domain Validation Perplexity")
    axes[1].set_xlabel("Tokens Seen (M)")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "track2_domain_scaling.png", dpi=150)
    plt.close(fig)

    # 2. Induction phase transition
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(xs, [r["induction"]["max_prev_token"] for r in dev], label="Max Prev-Token Attn", color="#2563eb", marker="o", linewidth=2)
    ax.plot(xs, [r["induction"]["max_induction"] for r in dev], label="Max Induction Attn", color="#7c3aed", marker="s", linewidth=2)
    ax.plot(xs, [r["induction"]["copy_acc"] for r in dev], label="Random-Token Copy Acc", color="#db2777", marker="^", linewidth=2)
    ax.axhline(0.068, color="#64748b", linestyle="--", linewidth=1.2, label="Track 1 TinyStories Ceiling (18M-modern = 0.068)")
    ax.set_title("Track 2 (24M 3-Domain + Python) Induction-Head Phase Transition")
    ax.set_xlabel("Tokens Seen (M)")
    ax.set_ylabel("Score / Accuracy")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_dir / "track2_induction_phase_transition.png", dpi=150)
    plt.close(fig)

    # 2b. Natural-text (order-dependent) induction per domain
    if dev and dev[0].get("natural_induction"):
        colors_n = {"cosmopedia": "#2563eb", "fineweb": "#16a34a", "python": "#ea580c"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for dom, col in colors_n.items():
            if dom not in dev[0]["natural_induction"]:
                continue
            axes[0].plot(xs, [r["natural_induction"][dom]["order_gain"] for r in dev], label=dom, color=col, marker="o", linewidth=2)
            axes[1].plot(xs, [r["natural_induction"][dom]["max_induction"] for r in dev], label=dom, color=col, marker="o", linewidth=2)
        for name, v in TRACK1_NATURAL_ORDER_GAIN.items():
            axes[0].axhline(v, color="#64748b", linestyle=":", linewidth=1)
            axes[0].text(xs[-1], v, f" T1 {name}", fontsize=7, va="bottom", ha="right", color="#64748b")
        axes[0].set_title("Order-Dependent Copying: loss(shuffled prefix) - loss(exact repeat)")
        axes[0].set_xlabel("Tokens Seen (M)")
        axes[0].set_ylabel("nats")
        axes[0].grid(alpha=0.3)
        axes[0].legend()
        axes[1].set_title("Max Induction Attention on Natural Repeated Text")
        axes[1].set_xlabel("Tokens Seen (M)")
        axes[1].set_ylabel("attention to token after previous occurrence")
        axes[1].axhline(0.146, color="#64748b", linestyle=":", linewidth=1)
        axes[1].text(xs[-1], 0.146, " T1 baseline-9m L5H0 (TinyStories)", fontsize=7, va="bottom", ha="right", color="#64748b")
        axes[1].grid(alpha=0.3)
        axes[1].legend()
        plt.tight_layout()
        plt.savefig(fig_dir / "track2_natural_text_induction.png", dpi=150)
        plt.close(fig)

    # 3. Code-vs-Prose modularity
    mod = report.get("code_vs_prose_modularity")
    if mod:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        layers = [r["layer"] for r in mod["per_layer_mlp"]]
        py_f = [r["python_specialist_frac"] * 100 for r in mod["per_layer_mlp"]]
        pr_f = [r["prose_specialist_frac"] * 100 for r in mod["per_layer_mlp"]]
        w = 0.38
        axes[0].bar([l - w / 2 for l in layers], py_f, width=w, label="Python-specialist (d > 1)", color="#ea580c")
        axes[0].bar([l + w / 2 for l in layers], pr_f, width=w, label="Prose-specialist (d < -1)", color="#2563eb")
        axes[0].set_title("MLP Neuron Domain Specialization by Layer")
        axes[0].set_xlabel("Layer")
        axes[0].set_ylabel("% of Neurons with |Cohen's d| > 1.0")
        axes[0].set_xticks(layers)
        axes[0].grid(axis="y", alpha=0.3)
        axes[0].legend()

        grid = np.array(mod["attn_entropy_diff_code_minus_prose"], dtype=float)
        vmax = max(float(np.abs(grid).max()), 0.1)
        im = axes[1].imshow(grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        axes[1].set_title("Attention Entropy Shift (Python - Prose)")
        axes[1].set_xlabel("Head")
        axes[1].set_ylabel("Layer")
        axes[1].set_xticks(range(grid.shape[1]))
        axes[1].set_yticks(range(grid.shape[0]))
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(fig_dir / "track2_code_vs_prose_modularity.png", dpi=150)
        plt.close(fig)


def evaluate_track2(
    run_dir: Path,
    cfg_path: Path,
    data_dir: Path,
    out_dir: Path,
    device_arg: str = "auto",
    val_batches: int = 16,
    batch_size: int = 8,
    natural_seg_len: int = 100,
    natural_n_segs: int = 128,
) -> dict[str, Any]:
    device = resolve_device(device_arg)
    cfg = ModelConfig.from_dict(yaml.safe_load(cfg_path.read_text())["model"])
    ckpts = list_track2_checkpoints(run_dir)
    if not ckpts:
        raise FileNotFoundError(f"No round_*_tokens_*.safetensors checkpoints found under {run_dir}")

    domain_batches: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for dom, fname in DOMAIN_FILES.items():
        p = data_dir / fname
        if p.exists():
            domain_batches[dom] = load_val_batches(p, cfg.seq_len, max_batches=val_batches, batch_size=batch_size)

    # Fixed natural-text segments per domain, shared by every checkpoint
    nat_seg_len = min(natural_seg_len, (cfg.seq_len - 1) // 2)
    natural_segs: dict[str, torch.Tensor] = {}
    for dom, fname in DOMAIN_FILES.items():
        p = data_dir / fname
        if p.exists():
            segs = sample_natural_segments(p, nat_seg_len, natural_n_segs, seed=0)
            if len(segs) >= 2:
                natural_segs[dom] = segs

    dev_rows: list[dict[str, Any]] = []
    final_model: TinyLM | None = None
    for ckpt in ckpts:
        round_id, tokens = parse_round_and_tokens(ckpt)
        model = load_model(cfg, ckpt, device)
        dom_metrics = {
            dom: eval_domain_loss(model, batches, device)
            for dom, batches in domain_batches.items()
            if batches
        }
        ind = run_synthetic_induction_probe(model, device)
        nat = {dom: run_natural_text_induction_probe(model, segs, device) for dom, segs in natural_segs.items()}
        dev_rows.append({
            "round_id": round_id,
            "tokens": tokens,
            "checkpoint": ckpt.name,
            "domains": dom_metrics,
            "induction": ind,
            "natural_induction": nat,
        })
        dom_str = " ".join(f"{k}={v['loss']:.3f}" for k, v in dom_metrics.items())
        nat_str = " ".join(f"{k}:og={v['order_gain']:.2f},ind={v['max_induction']:.3f}" for k, v in nat.items())
        print(
            f"R{round_id:02d} ({tokens/1e6:5.1f}M tok) | {dom_str} | "
            f"prevTok={ind['max_prev_token']:.3f} ind={ind['max_induction']:.3f} ({ind['top_induction_head']}) "
            f"copy={ind['copy_acc']:.4f} | natural {nat_str}"
        )
        final_model = model

    assert final_model is not None
    modularity: dict[str, Any] | None = None
    if "python" in domain_batches and ("cosmopedia" in domain_batches or "fineweb" in domain_batches):
        prose = domain_batches.get("cosmopedia", [])[:4] + domain_batches.get("fineweb", [])[:4]
        modularity = analyze_code_vs_prose_modularity(
            final_model, domain_batches["python"], prose, device, max_batches=min(8, val_batches)
        )

    generations: dict[str, str] = {}
    tok_path = data_dir / "tokenizer.json"
    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        for dom, prompt in SAMPLE_PROMPTS.items():
            generations[dom] = generate_sample(final_model, tok, prompt, device)

    report: dict[str, Any] = {
        "config": str(cfg_path),
        "device": str(device),
        "num_parameters": final_model.num_parameters(),
        "developmental": dev_rows,
        "code_vs_prose_modularity": modularity,
        "generations": generations,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "track2_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_track2_figures(report, out_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Track 2 (24M 3-Domain DiLoCo) checkpoints.")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/tinylm-25m-diloco"))
    parser.add_argument("--config", type=Path, default=Path("configs/tinylm_25m_diloco.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/artifacts_multidomain"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/track2"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--natural-seg-len", type=int, default=100, help="natural-text induction probe segment length")
    parser.add_argument("--natural-n-segs", type=int, default=128, help="natural-text induction probe segments per domain")
    args = parser.parse_args()

    evaluate_track2(
        run_dir=args.run_dir,
        cfg_path=args.config,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        device_arg=args.device,
        val_batches=args.val_batches,
        batch_size=args.batch_size,
        natural_seg_len=args.natural_seg_len,
        natural_n_segs=args.natural_n_segs,
    )
    print(f"Saved Track 2 evaluation report & figures -> {args.out_dir}")


if __name__ == "__main__":
    main()
