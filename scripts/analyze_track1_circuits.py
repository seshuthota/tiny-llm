"""Deep-dive developmental & causal circuit comparison across Track 1 architectures.

Compares GPT-2 (learned pos + GELU + LayerNorm) vs Modern (RoPE + SwiGLU + RMSNorm)
at both 9M and 18M scales:
  1. Developmental trajectories (0M -> 100M tokens):
     - Overall 200-pair narrative diagnostic accuracy
     - Entity-tracking accuracy (50 pairs)
     - Synthetic [seg][seg] induction-head & prev-token head strength
  2. Causal activation patching on matched-length entity-tracking pairs (final ckpt):
     - Layer-level MLP restoration (mlp_post.{layer})
     - Head-level attention restoration grid (attn_z.{layer})

Usage:
  .venv/bin/python scripts/analyze_track1_circuits.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer

from interpretability.interventions import patch_attention_head, run_with_cache
from model.config import ModelConfig
from model.transformer import TinyLM

MODEL_SPECS = [
    ("baseline-9m-s42", Path("."), Path("configs/tinylm_9m.yaml"), "#64748b", "--"),
    ("t1-9m-modern", Path("runs/tinylm-t1-9m-modern"), Path("configs/tinylm_9m_modern.yaml"), "#2563eb", "-"),
    ("t1-18m", Path("runs/tinylm-t1-18m"), Path("configs/tinylm_18m.yaml"), "#ea580c", "--"),
    ("t1-18m-modern", Path("runs/tinylm-t1-18m-modern"), Path("configs/tinylm_18m_modern.yaml"), "#16a34a", "-"),
]


def _parse_tokens_from_ckpt(path: Path) -> int:
    m = re.search(r"tokens_(\d+)", path.name)
    return int(m.group(1)) if m else 0


def _list_checkpoints(run_dir: Path) -> list[Path]:
    dev_dir = run_dir / "checkpoints" / "developmental"
    if dev_dir.exists():
        ckpts = sorted(dev_dir.glob("tokens_*.safetensors"), key=_parse_tokens_from_ckpt)
        if ckpts:
            return ckpts
    return sorted(
        run_dir.glob("**/checkpoints/developmental/tokens_*.safetensors"),
        key=_parse_tokens_from_ckpt,
    )


def _load_model(cfg_path: Path, ckpt_path: Path) -> TinyLM:
    cfg = ModelConfig.from_dict(yaml.safe_load(cfg_path.read_text())["model"])
    model = TinyLM(cfg)
    sd = load_file(str(ckpt_path))
    if "lm_head.weight" not in sd and cfg.tie_embeddings:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def _eval_diagnostics_fast(
    model: TinyLM,
    encoded_pairs: list[tuple[list[int], int, int, str]],
) -> dict[str, float]:
    by_cat: dict[str, list[float]] = {}
    all_hits: list[float] = []
    # Group by prompt length for batched forward passes
    by_len: dict[int, list[tuple[list[int], int, int, str]]] = {}
    for item in encoded_pairs:
        by_len.setdefault(len(item[0]), []).append(item)

    for length, batch in by_len.items():
        x = torch.tensor([b[0] for b in batch], dtype=torch.long)
        logits, _ = model(x)
        last = logits[:, -1, :]
        for i, (_, tid, did, cat) in enumerate(batch):
            hit = 1.0 if float(last[i, tid]) > float(last[i, did]) else 0.0
            all_hits.append(hit)
            by_cat.setdefault(cat, []).append(hit)

    out = {"overall": sum(all_hits) / max(len(all_hits), 1)}
    for cat, vals in by_cat.items():
        out[cat] = sum(vals) / max(len(vals), 1)
    return out


@torch.no_grad()
def _induction_probe(model: TinyLM, vocab_size: int, seed: int = 42) -> dict[str, Any]:
    torch.manual_seed(seed)
    B, S = 16, 64
    seg = torch.randint(10, vocab_size, (B, S))
    seq = torch.cat([seg, seg], dim=1)
    cache: dict[str, torch.Tensor] = {}
    logits, _ = model(seq, cache=cache)
    preds = logits[:, S:-1].argmax(dim=-1)
    copy_acc = float((preds == seg[:, 1:]).float().mean().item())

    pos_q = torch.arange(S, 2 * S - 1)
    pos_k_ind = pos_q - S + 1
    pos_k_pt = pos_q - 1

    ind_grid = torch.zeros(model.config.n_layer, model.config.n_head)
    pt_grid = torch.zeros(model.config.n_layer, model.config.n_head)
    for l in range(model.config.n_layer):
        attn = cache[f"attn_pattern.{l}"]
        ind_grid[l] = attn[:, :, pos_q, pos_k_ind].mean(dim=(0, 2))
        pt_grid[l] = attn[:, :, pos_q, pos_k_pt].mean(dim=(0, 2))

    max_ind_val, max_ind_idx = ind_grid.view(-1).max(0)
    il, ih = divmod(int(max_ind_idx.item()), model.config.n_head)
    max_pt_val, max_pt_idx = pt_grid.view(-1).max(0)
    pl, ph = divmod(int(max_pt_idx.item()), model.config.n_head)
    return {
        "copy_acc": copy_acc,
        "max_induction": float(max_ind_val.item()),
        "top_induction_head": f"L{il}H{ih}",
        "max_prev_token": float(max_pt_val.item()),
        "top_prev_token_head": f"L{pl}H{ph}",
    }


@torch.no_grad()
def _run_entity_patching(
    model: TinyLM,
    tok: Tokenizer,
    pairs: list[dict[str, Any]],
    max_pairs: int = 24,
) -> dict[str, Any]:
    """Causal activation patching on matched-length entity_tracking pairs."""
    n_layer = model.config.n_layer
    n_head = model.config.n_head

    mlp_rest_sum = torch.zeros(n_layer, dtype=torch.float64)
    head_rest_sum = torch.zeros((n_layer, n_head), dtype=torch.float64)
    clean_diffs: list[float] = []
    corr_diffs: list[float] = []
    n_used = 0

    for p in pairs:
        if p.get("category") != "entity_tracking":
            continue
        if "corrupted_prompt" not in p:
            continue
        c_ids = tok.encode(p["clean_prompt"]).ids
        x_ids = tok.encode(p["corrupted_prompt"]).ids
        t_ids = tok.encode(p["target"]).ids
        d_ids = tok.encode(p["distractor"]).ids
        if len(c_ids) != len(x_ids) or len(t_ids) != 1 or len(d_ids) != 1:
            continue

        clean_t = torch.tensor([c_ids], dtype=torch.long)
        corr_t = torch.tensor([x_ids], dtype=torch.long)
        tid, did = t_ids[0], d_ids[0]

        clean_logits, clean_cache = run_with_cache(model, clean_t)
        corr_logits, _ = run_with_cache(model, corr_t)

        c_diff = float((clean_logits[0, -1, tid] - clean_logits[0, -1, did]).item())
        x_diff = float((corr_logits[0, -1, tid] - corr_logits[0, -1, did]).item())
        denom = c_diff - x_diff
        if denom < 0.5:
            # Skip pairs where the model has no clean-vs-corrupted separation
            continue

        clean_diffs.append(c_diff)
        corr_diffs.append(x_diff)
        n_used += 1

        # 1. Layer-level MLP restoration
        for l in range(n_layer):
            clean_mlp = clean_cache[f"mlp_post.{l}"]

            def _mlp_hook(h: torch.Tensor, src: torch.Tensor = clean_mlp) -> torch.Tensor:
                return src

            logits_p, _ = model(corr_t, hooks={f"mlp_post.{l}": _mlp_hook})
            p_diff = float((logits_p[0, -1, tid] - logits_p[0, -1, did]).item())
            mlp_rest_sum[l] += (p_diff - x_diff) / denom

        # 2. Head-level attention restoration
        for l in range(n_layer):
            for h in range(n_head):
                logits_p = patch_attention_head(model, corr_t, clean_cache, l, h)
                p_diff = float((logits_p[0, -1, tid] - logits_p[0, -1, did]).item())
                head_rest_sum[l, h] += (p_diff - x_diff) / denom

        if n_used >= max_pairs:
            break

    if n_used == 0:
        return {"n_pairs": 0, "mlp_restoration": [], "head_restoration": []}

    mlp_rest = (mlp_rest_sum / n_used).tolist()
    head_rest = (head_rest_sum / n_used).tolist()

    flat_heads = [
        (float(head_rest[l][h]), f"L{l}H{h}")
        for l in range(n_layer)
        for h in range(n_head)
    ]
    flat_heads.sort(key=lambda t: t[0], reverse=True)

    return {
        "n_pairs": n_used,
        "mean_clean_logit_diff": float(np.mean(clean_diffs)),
        "mean_corrupted_logit_diff": float(np.mean(corr_diffs)),
        "mlp_restoration": [round(v, 4) for v in mlp_rest],
        "head_restoration": [[round(v, 4) for v in row] for row in head_rest],
        "top_5_heads": [{"head": name, "restoration": round(val, 4)} for val, name in flat_heads[:5]],
    }


def _plot_developmental(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    panels = [
        ("overall", "Overall Narrative Diagnostics (200 pairs)", (0.45, 1.02)),
        ("entity_tracking", "Entity Tracking Accuracy (50 pairs)", (0.40, 1.02)),
        ("max_prev_token", "Max Previous-Token Head Attn", (0.0, 1.02)),
        ("max_induction", "Max Synthetic Induction Head Attn", (0.0, 0.25)),
    ]

    for name, _, _, color, ls in MODEL_SPECS:
        traj = results[name]["developmental"]
        if not traj:
            continue
        xs = [r["tokens"] / 1e6 for r in traj]
        for ax, (key, title, ylim) in zip(axes.flat, panels):
            if key in ("overall", "entity_tracking"):
                ys = [r["diag"].get(key, float("nan")) for r in traj]
            else:
                ys = [r["induction"][key] for r in traj]
            ax.plot(xs, ys, label=name, color=color, linestyle=ls, marker="o", markersize=3.5, linewidth=2.0)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Training Tokens (M)")
            ax.set_ylim(*ylim)
            ax.grid(alpha=0.3)

    axes[0, 0].legend(fontsize=9, loc="lower right")
    fig.suptitle("Track 1 Developmental Trajectories: GPT-2 vs Modern (RoPE + SwiGLU)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out_path}")


def _plot_circuits(results: dict[str, Any], out_path: Path) -> None:
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15])

    # Top row spans all 4 cols: Layer-level MLP restoration
    ax_mlp = fig.add_subplot(gs[0, :])
    for name, _, _, color, ls in MODEL_SPECS:
        patch = results[name]["entity_patching"]
        mlp_r = patch["mlp_restoration"]
        if not mlp_r:
            continue
        # Normalize layer index to [0, 1] depth so 8-layer and 12-layer models align cleanly
        n_l = len(mlp_r)
        xs = [i / max(n_l - 1, 1) for i in range(n_l)]
        ax_mlp.plot(
            xs,
            mlp_r,
            label=f"{name} ({n_l}L, n={patch['n_pairs']})",
            color=color,
            linestyle=ls,
            marker="o",
            linewidth=2.2,
        )
    ax_mlp.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax_mlp.set_title("Entity-Tracking Causal Restoration by MLP Layer (Normalized Depth 0 -> 1)", fontsize=12, fontweight="bold")
    ax_mlp.set_xlabel("Normalized Layer Depth (0 = Layer 0, 1 = Final Layer)")
    ax_mlp.set_ylabel("Fractional Logit-Diff Restoration")
    ax_mlp.grid(alpha=0.3)
    ax_mlp.legend(fontsize=9, loc="upper right")

    # Bottom row: 4 head-level restoration heatmaps
    for idx, (name, _, _, _, _) in enumerate(MODEL_SPECS):
        ax = fig.add_subplot(gs[1, idx])
        grid = np.array(results[name]["entity_patching"]["head_restoration"], dtype=float)
        if grid.size == 0:
            ax.set_title(f"{name} (no data)")
            continue
        im = ax.imshow(grid, cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
        top1 = results[name]["entity_patching"]["top_5_heads"][0]
        ax.set_title(f"{name}\nTop: {top1['head']} ({top1['restoration']:+.2f})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Head")
        if idx == 0:
            ax.set_ylabel("Layer")
        ax.set_xticks(range(grid.shape[1]))
        ax.set_yticks(range(grid.shape[0]))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Entity-Tracking Causal Circuits: GPT-2 vs Modern (RoPE + SwiGLU)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out_path}")


def main() -> None:
    tok = Tokenizer.from_file("data/artifacts/tokenizer.json")
    pairs = json.loads(Path("evaluation/diagnostics_data.json").read_text())

    encoded_pairs: list[tuple[list[int], int, int, str]] = []
    for p in pairs:
        ids = tok.encode(p["clean_prompt"]).ids
        t_ids = tok.encode(p["target"]).ids
        d_ids = tok.encode(p["distractor"]).ids
        if len(t_ids) == 1 and len(d_ids) == 1:
            encoded_pairs.append((ids, t_ids[0], d_ids[0], p["category"]))

    results: dict[str, Any] = {}
    for name, run_dir, cfg_path, _, _ in MODEL_SPECS:
        ckpts = _list_checkpoints(run_dir)
        print(f"\n=== {name} ({len(ckpts)} checkpoints) ===")
        dev_rows: list[dict[str, Any]] = []
        final_model: TinyLM | None = None

        for ckpt in ckpts:
            tokens = _parse_tokens_from_ckpt(ckpt)
            model = _load_model(cfg_path, ckpt)
            diag = _eval_diagnostics_fast(model, encoded_pairs)
            ind = _induction_probe(model, model.config.vocab_size)
            dev_rows.append({
                "tokens": tokens,
                "checkpoint": ckpt.name,
                "diag": {k: round(v, 4) for k, v in diag.items()},
                "induction": ind,
            })
            print(
                f"  {tokens/1e6:5.1f}M tok | diag={diag['overall']:.3f} "
                f"ent={diag.get('entity_tracking', 0.0):.3f} | "
                f"prevTok={ind['max_prev_token']:.3f} ({ind['top_prev_token_head']}) "
                f"ind={ind['max_induction']:.3f} ({ind['top_induction_head']})"
            )
            final_model = model

        assert final_model is not None
        print(f"  Running entity-tracking causal activation patching on final ckpt...")
        patching = _run_entity_patching(final_model, tok, pairs, max_pairs=24)
        print(
            f"  Patching (n={patching['n_pairs']}): "
            f"MLP L0={patching['mlp_restoration'][0]:+.3f}, "
            f"top heads={patching['top_5_heads'][:3]}"
        )
        results[name] = {
            "developmental": dev_rows,
            "entity_patching": patching,
        }

    out_json = Path("results/track1_circuits.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved JSON -> {out_json}")

    _plot_developmental(results, Path("results/figures/track1_developmental_curves.png"))
    _plot_circuits(results, Path("results/figures/track1_circuit_comparison.png"))


if __name__ == "__main__":
    main()
