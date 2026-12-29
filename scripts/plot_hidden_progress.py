"""Plot results_track3/hidden_progress/analysis_s{42,43}.json -> results_track3/figures/hidden_progress.png."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [43, 42]
D = Path("results_track3/hidden_progress")
OUT = Path("results_track3/figures/hidden_progress.png")


def escape_step(rows, thr=0.5):
    """First checkpoint where depth-0 accuracy (queried variable never touched) exceeds thr."""
    return next((r["step"] for r in rows if r["by_depth"]["0"]["acc"] > thr), None)


def main() -> None:
    data = {s: json.loads((D / f"analysis_s{s}.json").read_text())["rows"] for s in SEEDS}
    fig, axes = plt.subplots(len(SEEDS), 5, figsize=(25, 4.6 * len(SEEDS)))
    for row_i, s in enumerate(SEEDS):
        rows = data[s]
        st = [r["step"] for r in rows]
        esc = escape_step(rows)
        ax = axes[row_i]

        a = ax[0]
        a.plot(st, [r["val_acc"] for r in rows], label="val accuracy", color="k", lw=2)
        a.plot(st, [r["agree_naive"] for r in rows], label="agrees with naive shortcut", color="tab:orange")
        a.plot(st, [r["p_correct_over_live"] for r in rows], label="p(correct) / p(live values)", color="tab:blue")
        a.plot(st, [r["acc_when_naive_wrong"] for r in rows], label="acc where shortcut is wrong", color="tab:red")
        a.set_title(f"seed {s}: output behaviour")
        a.set_ylim(0, 1.02)

        a = ax[1]
        a.plot(st, [r["val_loss"] for r in rows], color="k", lw=2, label="val answer loss (all)")
        for d, c in zip(["1", "2", "3"], ["tab:green", "tab:purple", "tab:brown"]):
            a.plot(st, [r["by_depth"].get(d, {}).get("loss") for r in rows], color=c, label=f"loss, depth {d}")
        a.set_title("answer loss by dependency depth")

        a = ax[2]
        base = rows[0]["probes"]
        for li, c in zip(range(4), ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
            k = f"resid_post.{li}|query"
            a.plot(st, [r["probes"][k]["acc_hard_swap"] - base[k]["acc_hard_swap"] for r in rows], color=c,
                    label=f"after block {li}, query pos")
        k = "resid_post.3|sep6"
        a.plot(st, [r["probes"][k]["acc_hard_swap"] - base[k]["acc_hard_swap"] for r in rows], color="tab:red",
               ls="--", label="after block 3, last SEP")
        a.axhline(0, color="grey", lw=0.8)
        a.set_title("linear probe for swapped values: gain over random init")

        a = ax[3]
        a.plot(st, [r["cka_final_vs_last_ckpt"] for r in rows], color="tab:blue", label="CKA with last ckpt (query pos)")
        w0 = rows[-1]["w_dist_from_init"]
        a.plot(st, [r["w_dist_to_last"] / rows[0]["w_dist_to_last"] for r in rows], color="tab:gray",
               label="weight distance to last ckpt (rel.)")
        a.plot(st, [r["live_mass"] for r in rows], color="tab:green", label="p(any live value)")
        a.set_title("representation and weights")
        a.set_ylim(0, 1.02)
        _ = w0

        a = ax[4]
        for li, c in zip(range(4), ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
            a.plot(st[1:], [r["attn_to_query_var"][str(li)] for r in rows[1:]], color=c,
                   label=f"layer {li} (best head)")
        a.set_yscale("log")
        a.set_title("attention: query position → tokens naming the queried variable")

        for a in ax:
            if esc:
                a.axvline(esc, color="k", ls="--", lw=0.8)
            a.set_xlabel("training step")
            a.legend(fontsize=7)
    fig.suptitle("Hidden progress during the state-tracking plateau (4 layers, 6 ops, fresh data). "
                 "Dashed line: escape (first checkpoint with depth-0 accuracy > 0.5)", fontsize=12)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
