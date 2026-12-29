"""Plot results_track3/depth_sweep.json -> results/figures/track3_depth_vs_hops.png (3 panels)."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = json.loads(Path("results_track3/depth_sweep.json").read_text())["runs"]
base_steps = min(r["steps"] for r in runs)


def agg(filter_fn, key_fn):
    d = defaultdict(list)
    for r in runs:
        if filter_fn(r):
            d[key_fn(r)].append(r)
    return dict(sorted(d.items()))


fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
# Panel 1: n_layer=4, vary n_ops
g = agg(lambda r: r["n_layer"] == 4 and r["steps"] == base_steps, lambda r: r["n_ops"])
for metric, style, lab in (("val_acc", "-o", "val acc"), ("train_acc", "--s", "train acc")):
    ax[0].plot(list(g), [sum(x["final"][metric] for x in v) / len(v) for v in g.values()], style, label=lab)
    for k, v in g.items():
        ax[0].scatter([k] * len(v), [x["final"][metric] for x in v], s=12, color="gray")
ax[0].axhline(1 / 16, color="gray", linestyle=":", label="chance (1/16)")
ax[0].set(title=f"4 layers: accuracy vs ops ({base_steps} steps)", xlabel="n_ops", ylabel="accuracy", ylim=(0, 1.05))
ax[0].legend(fontsize=8)

# Panel 2: n_ops=6, vary n_layer (+ long-training control)
g = agg(lambda r: r["n_ops"] == 6 and r["steps"] == base_steps, lambda r: r["n_layer"])
for metric, style, lab in (("val_acc", "-o", "val acc"), ("train_acc", "--s", "train acc")):
    ax[1].plot(list(g), [sum(x["final"][metric] for x in v) / len(v) for v in g.values()], style, label=lab)
long = [r for r in runs if r["steps"] > base_steps]
if long:
    ax[1].scatter([r["n_layer"] for r in long], [r["final"]["val_acc"] for r in long], marker="*", s=140, color="red",
                  label=f"val, {long[0]['steps']} steps", zorder=5)
    ax[1].scatter([r["n_layer"] for r in long], [r["final"]["train_acc"] for r in long], marker="*", s=140, color="orange",
                  label=f"train, {long[0]['steps']} steps", zorder=5)
ax[1].axhline(1 / 16, color="gray", linestyle=":")
ax[1].set(title="6 ops: accuracy vs layers", xlabel="n_layer", ylabel="accuracy", ylim=(0, 1.05))
ax[1].legend(fontsize=8)

# Panel 3: val acc by dependency depth, n_layer=4
g = agg(lambda r: r["n_layer"] == 4 and r["steps"] == base_steps, lambda r: r["n_ops"])
for ops, v in g.items():
    depths = sorted({int(d) for x in v for d, s in x["val_acc_by_dependency_depth"].items() if s["n"] >= 20})
    ax[2].plot(depths, [sum(x["val_acc_by_dependency_depth"][str(d)]["acc"] for x in v) / len(v) for d in depths],
               "-o", label=f"{ops} ops")
ax[2].axhline(1 / 16, color="gray", linestyle=":")
ax[2].set(title="4 layers: val acc by dependency depth (n>=20)", xlabel="ops on the queried variable's trace",
          ylabel="val accuracy", ylim=(0, 1.05))
ax[2].legend(fontsize=8)
fig.tight_layout()
out = Path("results/figures/track3_depth_vs_hops.png")
fig.savefig(out, dpi=130)
print("wrote", out)
