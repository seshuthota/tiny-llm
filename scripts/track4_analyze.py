"""Track 4 analysis: unblind the LLM-judge grades, aggregate per model, test-retest reliability, reference
ceiling, neuron auto-interp detection scores. Writes results/track4/summary.json and
results/figures/track4_llm_judge_scores.png.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/track4"
AXES = ["grammar", "coherence", "consistency", "creativity"]
ORDER = ["baseline-9m-s42@4M", "baseline-9m-s42@12M", "baseline-9m-s42@50M", "baseline-9m-s42",
         "t1-9m-s101", "t1-9m-s202", "t1-3m", "t1-18m", "t1-9m-modern", "t1-18m-modern"]


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    grades = json.loads((OUT / "story_grades.json").read_text())
    key = json.loads((OUT / "stories_key.json").read_text())
    by_model: dict[str, list] = {}
    by_prompt: dict[str, dict[int, float]] = {}
    for sid, g in grades.items():
        k = key[sid]
        g = dict(g, overall=float(np.mean([g[a] for a in AXES])))
        by_model.setdefault(k["model"], []).append(g)
        by_prompt.setdefault(k["model"], {})[k["prompt_id"]] = g["overall"]

    t1 = {m["name"]: m for m in json.loads((REPO / "results/track1_comparison.json").read_text())}
    dev = [json.loads(l) for l in (REPO / "results/developmental_eval.jsonl").read_text().splitlines() if l.strip()]
    def dev_row(tok):
        return min(dev, key=lambda r: abs(r["tokens_seen"] - tok))

    models = {}
    for name in ORDER:
        rows = by_model.get(name)
        if not rows:
            continue
        entry = {"n": len(rows)}
        for a in AXES + ["overall"]:
            v = [r[a] for r in rows]
            entry[a] = round(float(np.mean(v)), 3)
            entry[a + "_ci95"] = [round(c, 3) for c in boot_ci(v)]
        if "@" in name:
            tok = int(name.split("@")[1].rstrip("M")) * 1_000_000
            r = dev_row(tok)
            entry.update(tokens=r["tokens_seen"], val_loss=round(r["val_loss"], 3), diag_acc=r["diagnostics"]["clean"]["accuracy"])
        elif name in t1:
            entry.update(tokens=t1[name]["tokens"], val_loss=round(t1[name]["val_loss"], 3), diag_acc=t1[name]["diag_overall_acc"],
                         params=t1[name]["params"])
        models[name] = entry

    # paired comparisons by prompt (overall score), sign-flip permutation p-value
    def paired(a, b, n=10000, seed=0):
        common = sorted(set(by_prompt[a]) & set(by_prompt[b]))
        d = np.array([by_prompt[a][p] - by_prompt[b][p] for p in common])
        rng = np.random.default_rng(seed)
        null = (rng.choice([-1, 1], (n, len(d))) * d).mean(1)
        return {"a": a, "b": b, "n": len(d), "mean_diff": round(float(d.mean()), 3),
                "p_two_sided": round(float((np.abs(null) >= abs(d.mean())).mean()), 4)}

    comps = [paired(a, b) for a, b in [("t1-9m-modern", "baseline-9m-s42"), ("t1-18m-modern", "t1-18m"),
                                       ("t1-18m", "baseline-9m-s42"), ("baseline-9m-s42", "t1-3m"),
                                       ("baseline-9m-s42", "baseline-9m-s42@12M"), ("baseline-9m-s42@12M", "baseline-9m-s42@4M"),
                                       ("t1-18m-modern", "baseline-9m-s42")] if a in by_prompt and b in by_prompt]

    summary = {"judge": "gpt-6.3-astra (Maritime LLM gateway, direct stateless calls; model id checked on every reply)", "n_stories": len(grades),
               "models": models, "paired_comparisons_overall": comps}

    # calibration: reference stories + test-retest
    if (OUT / "extra_grades.json").exists():
        eg = json.loads((OUT / "extra_grades.json").read_text())
        ek = json.loads((OUT / "extra_key.json").read_text())
        ref = [eg[i] for i in eg if ek[i]["kind"] == "reference"]
        summary["reference_tinystories"] = {"n": len(ref), **{a: round(float(np.mean([r[a] for r in ref])), 3) for a in AXES},
                                            "overall": round(float(np.mean([np.mean([r[a] for a in AXES]) for r in ref])), 3)}
        pairs = [(grades[ek[i]["orig_id"]], eg[i]) for i in eg if ek[i]["kind"] == "retest" and ek[i]["orig_id"] in grades]
        rel = {}
        for a in AXES:
            x = np.array([p[0][a] for p in pairs]); y = np.array([p[1][a] for p in pairs])
            rel[a] = {"exact": round(float((x == y).mean()), 3), "within1": round(float((abs(x - y) <= 1).mean()), 3),
                      "pearson": round(float(np.corrcoef(x, y)[0, 1]), 3) if x.std() > 0 and y.std() > 0 else None}
        xo = np.array([np.mean([p[0][a] for a in AXES]) for p in pairs]); yo = np.array([np.mean([p[1][a] for a in AXES]) for p in pairs])
        rel["overall_pearson"] = round(float(np.corrcoef(xo, yo)[0, 1]), 3)
        rel["overall_mean_abs_diff"] = round(float(np.abs(xo - yo).mean()), 3)
        summary["test_retest"] = {"n": len(pairs), **rel}

    # neurons
    if (OUT / "neuron_labels.json").exists():
        nl = json.loads((OUT / "neuron_labels.json").read_text())
        summary["neurons"] = {
            "n": len(nl),
            "detection_acc_mean": round(float(np.mean([n["detection_acc"] for n in nl])), 3),
            "detection_acc_by_kind": {k: round(float(np.mean([n["detection_acc"] for n in nl if n["kind"] == k])), 3)
                                      for k in ("python", "prose")},
            "chance": 0.5,
            "frac_acc_ge_0.8": round(float(np.mean([n["detection_acc"] >= 0.8 for n in nl])), 3),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    # figure
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.7, 1]})
    names = [n for n in ORDER if n in models and "@" not in n]
    x = np.arange(len(names))
    cols = {"grammar": "#0f6e8c", "coherence": "#2f7d4f", "consistency": "#c2571a", "creativity": "#8a5cb8"}
    for i, a in enumerate(AXES):
        vals = [models[n][a] for n in names]
        err = np.array([[models[n][a] - models[n][a + "_ci95"][0], models[n][a + "_ci95"][1] - models[n][a]] for n in names]).T
        axs[0].bar(x + (i - 1.5) * 0.2, vals, 0.2, yerr=err, capsize=2, color=cols[a], label=a)
    if "reference_tinystories" in summary:
        for a in AXES:
            axs[0].axhline(summary["reference_tinystories"][a], color=cols[a], ls=":", lw=1)
    axs[0].set_xticks(x, names, rotation=20, ha="right")
    axs[0].set_ylim(1, 5.2)
    axs[0].set_ylabel("LLM-judge score (1-5), 95% CI")
    axs[0].set_title("Final Track 1 models (dotted: real TinyStories stories)")
    axs[0].legend(ncol=4, fontsize=8, loc="upper left")
    devn = [n for n in ORDER if n.startswith("baseline-9m-s42") and n in models]
    tk = [models[n]["tokens"] / 1e6 for n in devn]
    for a in AXES:
        axs[1].plot(tk, [models[n][a] for n in devn], "o-", color=cols[a], label=a)
    ax2 = axs[1].twinx()
    ax2.plot(tk, [models[n]["diag_acc"] for n in devn], "k--", label="diagnostic acc")
    ax2.set_ylabel("diagnostic accuracy")
    ax2.set_ylim(0.4, 1.0)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("tokens seen (M), baseline 9M")
    axs[1].set_ylabel("LLM-judge score")
    axs[1].set_title("Baseline over training")
    axs[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    figp = REPO / "results/figures/track4_llm_judge_scores.png"
    fig.savefig(figp, dpi=130)
    print(json.dumps({k: v for k, v in summary.items() if k != "models"}, indent=1))
    for n, e in models.items():
        print(f"{n:22s} " + " ".join(f"{a[:5]}={e[a]:.2f}" for a in AXES + ["overall"]))
    print("wrote", figp)


if __name__ == "__main__":
    main()
