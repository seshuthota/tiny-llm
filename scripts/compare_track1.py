"""Cross-model comparison across Baseline 9M + all Track 1 runs (3M, 9M x3 seeds, 9M-modern, 18M, 18M-modern).

Evaluates every downloaded run on:
  1. Final validation loss & perplexity (from metrics.jsonl / developmental_eval.jsonl)
  2. 200-pair narrative diagnostic accuracy (overall + entity/pronoun/causal/narrative)
  3. Synthetic repeated-random-token [seg][seg] induction-head probe (tests whether
     RoPE or 18M scale unlocks general induction heads on TinyStories)

Usage:
  .venv/bin/python scripts/compare_track1.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer

from model.config import ModelConfig
from model.transformer import TinyLM


@torch.no_grad()
def _eval_diagnostics(model: TinyLM, tok: Tokenizer, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    by_cat: dict[str, list[float]] = {}
    all_hits: list[float] = []
    for p in pairs:
        ids = tok.encode(p["clean_prompt"]).ids
        t_ids = tok.encode(p["target"]).ids
        d_ids = tok.encode(p["distractor"]).ids
        if len(t_ids) != 1 or len(d_ids) != 1:
            continue
        x = torch.tensor([ids], dtype=torch.long)
        logits, _ = model(x)
        last = logits[0, -1]
        hit = 1.0 if float(last[t_ids[0]]) > float(last[d_ids[0]]) else 0.0
        all_hits.append(hit)
        by_cat.setdefault(p["category"], []).append(hit)
    return {
        "overall_accuracy": sum(all_hits) / max(len(all_hits), 1),
        "by_category": {k: {"accuracy": sum(v) / max(len(v), 1)} for k, v in by_cat.items()},
    }

RUN_SPECS = [
    ("baseline-9m-s42", Path("."), Path("configs/tinylm_9m.yaml")),
    ("t1-3m", Path("runs/tinylm-t1-3m"), Path("configs/tinylm_3m.yaml")),
    ("t1-9m-s101", Path("runs/tinylm-t1-9m-s101"), Path("configs/tinylm_9m.yaml")),
    ("t1-9m-s202", Path("runs/tinylm-t1-9m-s202"), Path("configs/tinylm_9m.yaml")),
    ("t1-9m-modern", Path("runs/tinylm-t1-9m-modern"), Path("configs/tinylm_9m_modern.yaml")),
    ("t1-18m", Path("runs/tinylm-t1-18m"), Path("configs/tinylm_18m.yaml")),
    ("t1-18m-modern", Path("runs/tinylm-t1-18m-modern"), Path("configs/tinylm_18m_modern.yaml")),
]


def _find_final_checkpoint(run_dir: Path) -> Path | None:
    dev_dir = run_dir / "checkpoints" / "developmental"
    if not dev_dir.exists():
        # Also search one level deeper if tar extracted inside a subdir
        candidates = sorted(run_dir.glob("**/checkpoints/developmental/tokens_*.safetensors"))
        return candidates[-1] if candidates else None
    ckpts = sorted(dev_dir.glob("tokens_*.safetensors"))
    return ckpts[-1] if ckpts else None


def _read_final_val_loss(run_dir: Path) -> tuple[float | None, int | None]:
    for rel in ("results/metrics.jsonl", "metrics.jsonl"):
        p = run_dir / rel
        if p.exists():
            val_rows = [
                json.loads(line)
                for line in p.read_text().splitlines()
                if line.strip() and "val_loss" in line
            ]
            if val_rows:
                last = val_rows[-1]
                return float(last["val_loss"]), int(last.get("tokens", last.get("tokens_seen", 0)))
    for rel in ("results/developmental_eval.jsonl",):
        p = run_dir / rel
        if p.exists():
            rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            if rows:
                return float(rows[-1]["val_loss"]), int(rows[-1].get("tokens_seen", 0))
    return None, None


@torch.no_grad()
def _run_synthetic_induction_probe(model: TinyLM, vocab_size: int, seed: int = 42) -> dict[str, Any]:
    torch.manual_seed(seed)
    B, S = 32, 64
    seg = torch.randint(10, vocab_size, (B, S))
    seq = torch.cat([seg, seg], dim=1)
    cache: dict[str, torch.Tensor] = {}
    logits, _ = model(seq, cache=cache)
    preds = logits[:, S:-1].argmax(dim=-1)
    copy_acc = float((preds == seg[:, 1:]).float().mean().item())

    attn_keys = [k for k in cache.keys() if "attn_pattern" in k]
    prefix = attn_keys[0].split("0")[0]
    suffix = attn_keys[0].split("0", 1)[1]

    pos_q = torch.arange(S, 2 * S - 1)
    pos_k_ind = pos_q - S + 1
    pos_k_pt = pos_q - 1

    ind_grid = torch.zeros(model.config.n_layer, model.config.n_head)
    pt_grid = torch.zeros(model.config.n_layer, model.config.n_head)
    for l in range(model.config.n_layer):
        attn = cache[f"{prefix}{l}{suffix}"]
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


def _load_model(cfg_path: Path, ckpt_path: Path) -> TinyLM:
    cfg = ModelConfig.from_dict(yaml.safe_load(cfg_path.read_text())["model"])
    model = TinyLM(cfg)
    sd = load_file(str(ckpt_path))
    if "lm_head.weight" not in sd and cfg.tie_embeddings:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def _plot_comparison(summary: list[dict[str, Any]], out_path: Path) -> None:
    if len(summary) < 1:
        return
    names = [r["name"] for r in summary]
    x = range(len(names))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1: Final Validation Loss
    vls = [r["val_loss"] if r["val_loss"] is not None else float("nan") for r in summary]
    axes[0].bar(x, vls, color="#2563eb")
    axes[0].set_title("Final Validation Loss (lower is better)")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(names, rotation=30, ha="right")
    axes[0].set_ylabel("Val Loss (nats)")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Narrative Diagnostic Accuracy (Overall & Entity Tracking)
    ov = [r["diag_overall_acc"] for r in summary]
    ent = [r["diag_entity_acc"] for r in summary]
    w = 0.38
    axes[1].bar([i - w / 2 for i in x], ov, width=w, label="Overall (200 pairs)", color="#16a34a")
    axes[1].bar([i + w / 2 for i in x], ent, width=w, label="Entity Tracking (50)", color="#ea580c")
    axes[1].set_title("Narrative Diagnostic Accuracy")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(names, rotation=30, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Synthetic Induction Score & Copy Accuracy
    ind = [r["synthetic_induction"]["max_induction"] for r in summary]
    cpy = [r["synthetic_induction"]["copy_acc"] for r in summary]
    axes[2].bar([i - w / 2 for i in x], ind, width=w, label="Max Induction Attn", color="#7c3aed")
    axes[2].bar([i + w / 2 for i in x], cpy, width=w, label="Random Copy Acc", color="#db2777")
    axes[2].set_title("Synthetic [seg][seg] Induction Probe")
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels(names, rotation=30, ha="right")
    axes[2].set_ylim(0, 1.05)
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot -> {out_path}")


def main() -> None:
    tok_path = Path("data/artifacts/tokenizer.json")
    diag_path = Path("evaluation/diagnostics_data.json")
    tok = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None
    pairs = json.loads(diag_path.read_text()) if diag_path.exists() else None

    summary: list[dict[str, Any]] = []
    print(
        f"{'Run':16s} | {'Params':>7s} | {'ValLoss':>7s} | {'Diag':>5s} | {'Ent':>4s} | "
        f"{'Induct':>6s} ({'Head':>4s}) | {'CopyAcc':>7s}"
    )
    print("-" * 82)

    for name, run_dir, cfg_path in RUN_SPECS:
        ckpt = _find_final_checkpoint(run_dir)
        if ckpt is None:
            print(f"{name:16s} | (not yet downloaded)")
            continue
        model = _load_model(cfg_path, ckpt)
        n_params = model.num_parameters()
        val_loss, tokens = _read_final_val_loss(run_dir)

        diag_ov, diag_ent, diag_by_cat = 0.0, 0.0, {}
        run_tok_path = run_dir / "data" / "artifacts" / "tokenizer.json"
        active_tok = Tokenizer.from_file(str(run_tok_path)) if run_tok_path.exists() else tok
        if active_tok is not None and pairs is not None:
            diag = _eval_diagnostics(model, active_tok, pairs)
            diag_ov = float(diag["overall_accuracy"])
            diag_by_cat = {k: float(v["accuracy"]) for k, v in diag["by_category"].items()}
            diag_ent = diag_by_cat.get("entity_tracking", 0.0)

        ind = _run_synthetic_induction_probe(model, model.config.vocab_size)
        vl_s = f"{val_loss:7.4f}" if val_loss is not None else "    n/a"
        print(
            f"{name:16s} | {n_params/1e6:6.2f}M | {vl_s} | {diag_ov:5.2f} | {diag_ent:4.2f} | "
            f"{ind['max_induction']:6.3f} ({ind['top_induction_head']:>4s}) | {ind['copy_acc']:7.4f}"
        )
        summary.append({
            "name": name,
            "checkpoint": str(ckpt),
            "params": n_params,
            "tokens": tokens,
            "val_loss": val_loss,
            "diag_overall_acc": diag_ov,
            "diag_entity_acc": diag_ent,
            "diag_by_category": diag_by_cat,
            "synthetic_induction": ind,
        })

    out_json = Path("results/track1_comparison.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved summary -> {out_json}")
    _plot_comparison(summary, Path("results/figures/track1_comparison.png"))


if __name__ == "__main__":
    main()
