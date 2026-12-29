"""EXTENSION_PLAN Exp B (20%- vs 0%-Python, 2 seeds) and Exp A (py20-s42 continued to ~1B tokens): analysis.

Inputs (scripts/extension_eval.sh): results/extension/<run>/<tag>/{track2_eval.json, followups.json},
results/extension/python_syntax_*.json, runs/<run>/history.json.
Preregistered thresholds (EXTENSION_PLAN.md, written before any result):
  B: "Python accelerates induction" = py20 reaches prose order gain >= 0.3 nats (mean of cosmopedia, fineweb)
     at least 30M tokens earlier than py0, in both seeds. "Python strengthens induction" = the final (360M)
     between-arm gap in prose order gain exceeds the seed-to-seed spread within each arm.
  A: random-token copying "breaks out" = uniform-id top-1 >= 0.05 at S=32 AND loss copy gain >= 3 nats;
     modularity spreads = >= 0.5% of neurons with |d| > 1 in any of layers 5-8;
     Python coherence = ast.parse success rate (python_syntax_eval.py), 1B vs 360M.
Output: results/extension/summary.json, results/figures/extension_python_ablation.png, extension_1b.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXT = REPO / "results/extension"
FIG = REPO / "results/figures"
ARMS = {"py20": ["local-24m-py20-s42", "local-24m-py20-s43"], "py0": ["local-24m-py0-s42", "local-24m-py0-s43"]}
DOMS = ["cosmopedia", "fineweb", "python"]


def load(run, tag):
    d = EXT / run / tag
    ev = json.loads((d / "track2_eval.json").read_text()) if (d / "track2_eval.json").exists() else None
    fu = json.loads((d / "followups.json").read_text()) if (d / "followups.json").exists() else None
    return ev, fu


def curves(ev):
    rows = ev["developmental"]
    t = np.array([r["tokens"] for r in rows], float)
    loss = {d: np.array([r["domains"][d]["loss"] for r in rows]) for d in DOMS}
    og = {d: np.array([r["natural_induction"][d]["order_gain"] for r in rows]) for d in DOMS}
    og["prose"] = (og["cosmopedia"] + og["fineweb"]) / 2
    ind = np.array([r["induction"]["max_induction"] for r in rows])
    return t, loss, og, ind


def first_cross(t, y, thr):
    for i in range(1, len(t)):
        if y[i] >= thr > y[i - 1]:
            return float(t[i - 1] + (thr - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1]))
    return float(t[0]) if y[0] >= thr else None


def interp(t, y, x):
    return float(np.interp(x, t, y))


def sweep_at(fu, dist, S, n_rep=2, tokens=None):
    rows = [r for r in fu["random_copy_sweep"] if r["dist"] == dist and int(r["seg_len"]) == S and int(r["n_rep"]) == n_rep]
    if tokens is not None:
        rows = [r for r in rows if abs(r["tokens"] - tokens) < 20e6]
    return max(rows, key=lambda r: r["tokens"]) if rows else None


def main() -> None:
    S: dict = {"prereg": __doc__.split("Output:")[0].split("Preregistered thresholds")[1].strip()}
    data = {}
    for arm, runs in ARMS.items():
        for run in runs:
            ev, fu = load(run, "b360")
            if ev:
                data[run] = (arm, ev, fu)
    # ---- Exp B ----
    B = {"runs": {}}
    for run, (arm, ev, fu) in data.items():
        t, loss, og, ind = curves(ev)
        abl = fu["ablation"] if fu else {}
        none = abl.get("none")
        top3 = next((v for k, v in abl.items() if k.startswith("induction_top3")), None)
        rnd3 = next((v for k, v in abl.items() if k.startswith("random_x3")), None)
        rec = {"arm": arm, "final_tokens": float(t[-1]),
               "final_val_loss": {d: float(loss[d][-1]) for d in DOMS},
               "final_order_gain": {d: float(og[d][-1]) for d in DOMS + ["prose"]},
               "final_random_induction_attn": float(ind[-1]),
               "tokens_prose_order_gain_ge_0.3": first_cross(t, og["prose"], 0.3),
               "tokens_python_order_gain_ge_0.3": first_cross(t, og["python"], 0.3),
               "top_induction_heads": fu["top_natural_induction_heads"][:3] if fu else None}
        if arm == "py20":  # prose-matched: py20 at T has seen 0.8 T prose tokens
            rec["prose_tokens_final"] = 0.8 * float(t[-1])
        else:
            rec["prose_tokens_final"] = float(t[-1])
            rec["val_loss_at_288M_total(=py20 prose budget)"] = {d: interp(t, loss[d], 0.8 * 359989248) for d in DOMS}
            rec["order_gain_at_288M"] = {d: interp(t, og[d], 0.8 * 359989248) for d in DOMS + ["prose"]}
        if none and top3:
            rec["ablation_top3"] = {
                "heads": top3["heads"],
                "order_gain_removed_frac": {d: 1 - top3["natural"][d]["order_gain"] / none["natural"][d]["order_gain"]
                                            if none["natural"][d]["order_gain"] > 0.02 else None for d in DOMS},
                "random3_order_gain_removed_frac": {d: 1 - rnd3["natural"][d]["order_gain"] / none["natural"][d]["order_gain"]
                                                    if rnd3 and none["natural"][d]["order_gain"] > 0.02 else None for d in DOMS},
                "rand64_copy_gain": [none["random_copy_64"]["copy_gain"], top3["random_copy_64"]["copy_gain"]],
                "val_loss_rise": {d: top3["val_loss"][d] - none["val_loss"][d] for d in DOMS}}
        if fu:
            r32 = sweep_at(fu, "uniform", 32)
            rec["random_copy_S32_uniform"] = {k: r32[k] for k in ("copy_gain", "acc_last", "top5_last")} if r32 else None
        B["runs"][run] = rec

    def arm_vals(arm, f):
        return [f(B["runs"][r]) for r in ARMS[arm] if r in B["runs"]]

    if all(len([r for r in ARMS[a] if r in B["runs"]]) == 2 for a in ARMS):
        acc = []
        for s in ("s42", "s43"):
            a = B["runs"][f"local-24m-py20-{s}"]["tokens_prose_order_gain_ge_0.3"]
            b = B["runs"][f"local-24m-py0-{s}"]["tokens_prose_order_gain_ge_0.3"]
            acc.append(None if a is None or b is None else b - a)
        fin20 = arm_vals("py20", lambda r: r["final_order_gain"]["prose"])
        fin0 = arm_vals("py0", lambda r: r["final_order_gain"]["prose"])
        gap = float(np.mean(fin20) - np.mean(fin0))
        spread = float(max(np.ptp(fin20), np.ptp(fin0)))
        B["verdict"] = {
            "py0_minus_py20_tokens_to_prose_order_gain_0.3": acc,
            "python_accelerates_induction": bool(all(x is not None and x >= 30e6 for x in acc)),
            "final_prose_order_gain": {"py20": fin20, "py0": fin0},
            "gap_py20_minus_py0": gap, "max_within_arm_spread": spread,
            "python_strengthens_induction": bool(gap > spread),
            "final_val_loss_mean": {arm: {d: float(np.mean(arm_vals(arm, lambda r, d=d: r["final_val_loss"][d]))) for d in DOMS}
                                    for arm in ARMS},
            "py0_val_loss_at_matched_prose_tokens_mean": {d: float(np.mean([B["runs"][r]["val_loss_at_288M_total(=py20 prose budget)"][d]
                                                                            for r in ARMS["py0"]])) for d in DOMS},
        }
    S["exp_b"] = B

    # ---- Exp A ----
    A = {}
    ev, fu = load("local-24m-py20-s42", "a1b")
    if ev:
        t, loss, og, ind = curves(ev)
        A["curve"] = {"tokens": t.tolist(), "val_loss": {d: loss[d].tolist() for d in DOMS},
                      "order_gain": {d: og[d].tolist() for d in DOMS + ["prose"]}, "random_induction_attn": ind.tolist()}
        mod = ev["code_vs_prose_modularity"]["per_layer_mlp"]
        A["modularity_final"] = mod
        frac58 = max(r["python_specialist_frac"] + r["prose_specialist_frac"] for r in mod if 5 <= r["layer"] <= 8)
        A["modularity_spreads(>=0.5% in L5-8)"] = bool(frac58 >= 0.005)
        A["max_specialist_frac_L5_8"] = frac58
        if fu:
            sw = {}
            for r in fu["random_copy_sweep"]:
                if r["dist"] == "uniform" and int(r["seg_len"]) == 32 and int(r["n_rep"]) == 2:
                    sw[int(r["tokens"])] = {k: r[k] for k in ("copy_gain", "acc_last", "top5_last", "max_induction")}
            A["random_copy_S32_uniform_by_tokens"] = sw
            last = sw[max(sw)]
            A["random_copy_breaks_out"] = bool(last["acc_last"] >= 0.05 and last["copy_gain"] >= 3.0)
            none = fu["ablation"]["none"]
            top3 = next(v for k, v in fu["ablation"].items() if k.startswith("induction_top3"))
            A["ablation_top3_at_1B"] = {"heads": top3["heads"],
                                        "order_gain_removed_frac": {d: 1 - top3["natural"][d]["order_gain"] / none["natural"][d]["order_gain"]
                                                                    for d in DOMS}}
        A["generations_1B"] = ev.get("generations")
    syn = {}
    for p in EXT.glob("python_syntax*.json"):
        syn.update(json.loads(p.read_text()))
    A["python_syntax"] = {k: {"ast_parse_rate": v["ast_parse_rate"], "function_closed_rate": v["function_closed_rate"]}
                          for k, v in sorted(syn.items())}
    S["exp_a"] = A
    (EXT / "summary.json").write_text(json.dumps(S, indent=1))

    # ---- figures ----
    if data:
        fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
        col = {"py20": "tab:blue", "py0": "tab:orange"}
        for run, (arm, ev, fu) in data.items():
            t, loss, og, ind = curves(ev)
            ls = "-" if run.endswith("s42") else "--"
            lab = f"{arm} {run[-3:]}"
            ax[0].plot(t / 1e6, og["prose"], ls, color=col[arm], label=lab)
            ax[1].plot(t / 1e6, og["python"], ls, color=col[arm], label=lab)
            ax[2].plot(t / 1e6, ind, ls, color=col[arm], label=lab)
            ax[3].plot(t / 1e6, (loss["cosmopedia"] + loss["fineweb"]) / 2, ls, color=col[arm], label=lab)
        ax[0].axhline(0.3, color="grey", lw=0.8, ls=":")
        ax[0].set_title("natural-text order gain, prose (mean cosmo/fineweb)")
        ax[1].set_title("natural-text order gain, Python")
        ax[2].set_title("random-token induction attention (best head)")
        ax[3].set_title("prose val loss (mean cosmo/fineweb)"); ax[3].set_ylim(3, 6)
        for a in ax:
            a.set_xlabel("training tokens (M)"); a.legend(fontsize=8)
        fig.suptitle("Exp B: 24M model, 20% Python vs 0% Python (single-GPU AdamW, constant LR; solid s42, dashed s43)")
        fig.tight_layout(); fig.savefig(FIG / "extension_python_ablation.png", dpi=110)
    if A.get("curve"):
        c = A["curve"]
        t = np.array(c["tokens"]) / 1e6
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
        for d in DOMS:
            ax[0].plot(t, c["val_loss"][d], label=d)
            ax[1].plot(t, c["order_gain"][d], label=d)
        ax[0].set_title("val loss"); ax[1].set_title("natural-text order gain")
        sw = A.get("random_copy_S32_uniform_by_tokens", {})
        if sw:
            ks = sorted(sw)
            ax[2].plot(np.array(ks) / 1e6, [sw[k]["copy_gain"] for k in ks], marker="o", label="copy gain (nats)")
            ax2 = ax[2].twinx()
            ax2.plot(np.array(ks) / 1e6, [sw[k]["acc_last"] for k in ks], marker="s", color="tab:red", label="top-1")
            ax2.axhline(0.05, color="tab:red", ls=":", lw=0.8)
            ax2.set_ylabel("top-1 accuracy", color="tab:red")
        ax[2].axhline(3.0, color="grey", ls=":", lw=0.8)
        ax[2].set_title("uniform random tokens, S=32 (dotted: preregistered thresholds)")
        for a in ax:
            a.set_xlabel("training tokens (M)"); a.axvline(360, color="k", lw=0.6, ls="--"); a.legend(fontsize=8)
        fig.suptitle("Exp A: py20-s42 continued from 360M to 1B tokens (same optimizer state, constant LR)")
        fig.tight_layout(); fig.savefig(FIG / "extension_1b.png", dpi=110)
    print(json.dumps({"exp_b_verdict": B.get("verdict"), "exp_a": {k: v for k, v in A.items()
                                                                   if k not in ("curve", "modularity_final", "generations_1B")}},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
