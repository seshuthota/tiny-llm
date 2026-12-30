"""CIRCUIT_DYNAMICS_PLAN E4 figure: layer-0 precursor vs plateau escape across 8 seeds (+ the 2 earlier seeds).
Writes results/figures/e4_precursor.png from results_track3/e4/precursor.json and results_track3/hidden_progress/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1]
d = json.loads((R / "results_track3/e4/precursor.json").read_text())
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for r in d["runs"]:
    s = [x["step"] for x in r["rows"]]
    ax[0].plot(s, [x["attn0"] for x in r["rows"]], lw=1, alpha=0.8)
    ax[0].plot(s, [x["d0_acc"] for x in r["rows"]], lw=1, ls="--", alpha=0.5, color=ax[0].lines[-1].get_color())
ax[0].axhline(0.10, color="grey", ls=":", lw=0.8)
ax[0].axhline(0.50, color="grey", ls=":", lw=0.8)
ax[0].set_xlabel("training step")
ax[0].set_title("solid: layer-0 query→variable attention; dashed: depth-0 accuracy", fontsize=9)
pre = [r["precursor_step"] for r in d["runs"]]
esc = [r["escape_step"] for r in d["runs"]]
ax[1].scatter(pre, esc, label="seeds 44–51 (preregistered)")
ax[1].scatter([12000, 6000], [12500, 6250], marker="x", color="k", label="seeds 42, 43 (earlier)")
lo, hi = 4000, 14500
ax[1].plot([lo, hi], [lo, hi], color="grey", lw=0.8, ls=":")
ax[1].set_xlim(lo, hi); ax[1].set_ylim(lo, hi)
ax[1].set_xlabel("precursor step (attention ≥ 0.10)")
ax[1].set_ylabel("escape step (depth-0 accuracy ≥ 0.5)")
s = d["summary"]
ax[1].set_title(f"precursor first in {s['n_precursor_strictly_first']}/{s['n_seeds']}; Spearman ρ = {s['spearman_precursor_vs_escape']:.2f}", fontsize=9)
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(R / "results/figures/e4_precursor.png", dpi=130)
