"""CIRCUIT_DYNAMICS_PLAN E1 (batch size) and E3 step 2 (repetition mixes): crossings and figures.

Reads results/e1/<run>/track2_eval.json and results/e3/<run>/track2_eval.json (scripts/eval_track2.py), plus the
Track 2 DiLoCo eval (results/track2/track2_eval.json) as a reference curve.
Writes results/e1/summary.json, results/e3/summary.json and results/figures/e1_batch.png, e3_repetition.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.extension_analyze import curves, first_cross  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "results/figures"
THR = 0.3
E1 = {"e1-bs16k-s42": 16384, "e1-bs131k-s42": 131072}
DILOCO_TOK_PER_STEP = 8 * 16384  # tokens per sequential inner step across 8 workers
E3 = {"e3-rep000": 0.0, "e3-rep008": 0.08, "e3-rep036": 0.36, "e3-rep100": 1.0}


def load(path: Path):
    return curves(json.loads(path.read_text())) if path.exists() else None


def e1() -> None:
    out, fig = {}, plt.subplots(1, 2, figsize=(11, 4))[0]
    ax = fig.axes
    series = {name: (load(REPO / f"results/e1/{name}/track2_eval.json"), tps) for name, tps in E1.items()}
    series["Track 2 DiLoCo (8x16k)"] = (load(REPO / "results/track2/track2_eval.json"), DILOCO_TOK_PER_STEP)
    for name, (c, tps) in series.items():
        if c is None:
            continue
        t, _, og, ind = c
        x = first_cross(t, og["prose"], THR)
        out[name] = {"tokens_per_step": tps, "tokens_to_0.3": x, "steps_to_0.3": x / tps if x else None,
                     "final_tokens": float(t[-1]), "final_prose_order_gain": float(og["prose"][-1]),
                     "final_random_token_induction_attn": float(ind[-1])}
        ax[0].plot(t / 1e6, og["prose"], marker=".", label=name)
        ax[1].plot(t / tps, og["prose"], marker=".", label=name)
    for a, xl in zip(ax, ["tokens (M)", "sequential optimizer steps"]):
        a.axhline(THR, color="grey", ls=":", lw=0.8)
        a.set_xlabel(xl)
        a.set_ylabel("prose order gain (nats)")
        a.legend(fontsize=8)
    ax[0].set_title("Per token")
    ax[1].set_title("Per step")
    ax[1].set_xlim(0, 4000)
    fig.tight_layout()
    fig.savefig(FIG / "e1_batch.png", dpi=130)
    s, b = out.get("e1-bs16k-s42"), out.get("e1-bs131k-s42")
    if s and b and s["tokens_to_0.3"] and b["tokens_to_0.3"]:
        r = b["tokens_to_0.3"] / s["tokens_to_0.3"]
        step_ratio = b["steps_to_0.3"] / s["steps_to_0.3"]
        out["verdict"] = {"r_tokens": r, "step_ratio": step_ratio,
                          "batch_explains_gap": "yes" if r >= 4 else "no" if r <= 2 else "partial",
                          "step_equivalent_within_30pct": abs(step_ratio - 1) <= 0.3}
    (REPO / "results/e1/summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def e3() -> None:
    out, fig = {}, plt.figure(figsize=(6, 4))
    for name, p in E3.items():
        c = load(REPO / f"results/e3/{name}/track2_eval.json")
        if c is None:
            continue
        t, _, og, ind = c
        out[name] = {"p": p, "tokens_to_0.3": first_cross(t, og["prose"], THR),
                     "final_prose_order_gain": float(og["prose"][-1]),
                     "final_random_token_induction_attn": float(ind[-1])}
        plt.plot(t / 1e6, og["prose"], marker=".", label=f"{name} (p={p})")
    plt.axhline(THR, color="grey", ls=":", lw=0.8)
    plt.xlabel("tokens (M)")
    plt.ylabel("prose order gain (nats, unmodified val)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG / "e3_repetition.png", dpi=130)
    x = {k: v["tokens_to_0.3"] for k, v in out.items()}
    if all(x.get(k) for k in E3):
        b0 = x["e3-rep000"]
        out["verdict"] = {
            "A_rep008_within_5M_of_rep000": abs(x["e3-rep008"] - b0) <= 5e6,
            "B_rep100_ge_30pct_earlier": x["e3-rep100"] <= 0.7 * b0,
            "B_ordered": b0 >= x["e3-rep036"] >= x["e3-rep100"],
            "B_fails_rep100_within_5M": abs(x["e3-rep100"] - b0) <= 5e6}
    (REPO / "results/e3/summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


E2 = ["e2-bs131k-cos", "e2-sim-const", "e2-sim-cos"]


def e2() -> None:
    import math
    base, dil = 124901466.6, 229392221.8  # e1-bs131k-s42 and Track 2 DiLoCo crossings (results/e1/summary.json)
    out, fig = {}, plt.figure(figsize=(6, 4))
    for name in E2:
        c = load(REPO / f"results/e2_modal/{name}/track2_eval.json")
        if c is None:
            continue
        t, _, og, ind = c
        x = first_cross(t, og["prose"], THR)
        out[name] = {"tokens_to_0.3": x, "steps_to_0.3": x / 131072 if x else None,
                     "frac_of_log_gap": (math.log(x / base) / math.log(dil / base)) if x else None,
                     "final_prose_order_gain": float(og["prose"][-1]),
                     "final_random_token_induction_attn": float(ind[-1])}
        plt.plot(t / 1e6, og["prose"], marker=".", label=name)
    for name, path in [("e1-bs131k-s42", "results/e1/e1-bs131k-s42"), ("Track 2 DiLoCo (CPU)", "results/track2")]:
        c = load(REPO / path / "track2_eval.json")
        if c:
            plt.plot(c[0] / 1e6, c[2]["prose"], ls="--", label=name)
    plt.axhline(THR, color="grey", ls=":", lw=0.8)
    plt.xlim(0, 370)
    plt.xlabel("tokens (M), 131k tokens per sequential step")
    plt.ylabel("prose order gain (nats)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG / "e2_residual.png", dpi=130)
    x = {k: out[k]["tokens_to_0.3"] for k in out}
    if all(x.get(k) for k in E2):
        out["verdict"] = {
            "P1_schedule_minor_within_20pct": abs(x["e2-bs131k-cos"] / base - 1) <= 0.2,
            "P2_outer_opt_ge_187M": x["e2-sim-const"] >= 187e6,
            "P3_sim_cos_within_25pct_of_229M": abs(x["e2-sim-cos"] / dil - 1) <= 0.25,
            "accounts_for_residual(>=50% log gap)": {k: out[k]["frac_of_log_gap"] >= 0.5 for k in E2}}
    (REPO / "results/e2_modal/summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    e1()
    e3()
    if (REPO / "results/e2_modal").exists():
        e2()
