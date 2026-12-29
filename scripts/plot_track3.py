"""Plot Track 3 results: Modular Addition mod-97 Grokking + Symbolic State Tracking."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    grok = _load_jsonl(Path("results_track3/grokking_mod97/metrics.jsonl"))
    state = _load_jsonl(Path("results_track3/state_tracking/metrics.jsonl"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel 1: Mod-97 Grokking + Fourier Top-5 Energy
    ax = axes[0]
    steps = [r["step"] for r in grok]
    ax.plot(steps, [r["train_acc"] for r in grok], label="Train Acc", color="#64748b", linestyle="--", linewidth=1.8)
    ax.plot(steps, [r["val_acc"] for r in grok], label="Val Acc (Grokking)", color="#16a34a", linewidth=2.4)
    ax.plot(steps, [r["fourier_top5_frac"] for r in grok], label="Top-5 DFT Energy Frac", color="#7c3aed", linewidth=2.2)
    ax.axvline(1000, color="#db2777", linestyle=":", linewidth=1.3, label="Grokking Transition (~1000 steps)")
    ax.set_title("Track 3A: Mod-97 Addition Grokking (2L Transformer)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Accuracy / Fourier Energy Fraction")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel 2: 6-op SET/SWAP/INC State Tracking
    ax = axes[1]
    s_steps = [r["step"] for r in state]
    ax.plot(s_steps, [r["train_acc"] for r in state], label="Train Acc", color="#2563eb", linewidth=2.2)
    ax.plot(s_steps, [r["val_acc"] for r in state], label="Val Acc (4L vs 6-op chain)", color="#ea580c", linewidth=2.2)
    ax.axhline(1 / 16, color="#64748b", linestyle="--", linewidth=1.2, label="Random Chance (1/16 = 6.25%)")
    ax.set_title("Track 3B: 6-Op State Tracking (4L RoPE+SwiGLU)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 0.55)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Track 3: Synthetic Reasoning — Grokking Phase Transition vs State-Tracking Depth Barrier", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    out = Path("results/figures/track3_grokking_and_state_tracking.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out}")


if __name__ == "__main__":
    main()
