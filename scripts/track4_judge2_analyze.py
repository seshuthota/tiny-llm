"""EXTENSION_PLAN Exp D.1: compare judge 2 (gpt-5.5) with judge 1 (gpt-6.3-astra) on the same blinded stories.

Inputs: results/track4/story_grades.json, extra_grades.json (judge 1), story_grades_judge2.json,
extra_grades_judge2.json (judge 2), stories_key.json, extra_key.json, summary.json (val loss, diag acc).
Output: results/track4/judge2_summary.json, results/figures/track4_judge2_agreement.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/track4"
AXES = ["grammar", "coherence", "consistency", "creativity"]
FINAL7 = ["baseline-9m-s42", "t1-9m-s101", "t1-9m-s202", "t1-3m", "t1-18m", "t1-9m-modern", "t1-18m-modern"]
DEV = ["baseline-9m-s42@4M", "baseline-9m-s42@12M", "baseline-9m-s42@50M", "baseline-9m-s42"]


def overall(g):
    return float(np.mean([g[a] for a in AXES]))


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(x, y):
    return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1])


def main():
    key = json.loads((OUT / "stories_key.json").read_text())
    g1 = json.loads((OUT / "story_grades.json").read_text())
    g2 = json.loads((OUT / "story_grades_judge2.json").read_text())
    s1 = json.loads((OUT / "summary.json").read_text())["models"]
    ids = sorted(set(g1) & set(g2))
    res = {"judge1": "gpt-6.3-astra", "judge2": "gpt-5.5 (gateway id gpt-5.5-2026-04-23)",
           "note": "both judges are OpenAI models: the Maritime credit route offers no other model family",
           "n_stories": len(ids)}

    # per-story agreement
    per = {}
    for a in AXES + ["overall"]:
        x = np.array([overall(g1[i]) if a == "overall" else g1[i][a] for i in ids])
        y = np.array([overall(g2[i]) if a == "overall" else g2[i][a] for i in ids])
        per[a] = {"pearson": round(float(np.corrcoef(x, y)[0, 1]), 3), "spearman": round(spearman(x, y), 3),
                  "mean_j1": round(float(x.mean()), 3), "mean_j2": round(float(y.mean()), 3)}
        if a != "overall":
            per[a]["exact"] = round(float((x == y).mean()), 3)
            per[a]["within1"] = round(float((abs(x - y) <= 1).mean()), 3)
    res["per_story"] = per

    # per-model means under each judge
    models = {}
    for name in s1:
        sids = [i for i in ids if key[i]["model"] == name]
        o1 = [overall(g1[i]) for i in sids]
        o2 = [overall(g2[i]) for i in sids]
        models[name] = {"n": len(sids), "j1": round(float(np.mean(o1)), 3), "j2": round(float(np.mean(o2)), 3),
                        "val_loss": s1[name].get("val_loss"), "diag_acc": s1[name].get("diag_acc"),
                        **{f"j2_{a}": round(float(np.mean([g2[i][a] for i in sids])), 3) for a in AXES}}
    res["models"] = models
    m7 = [n for n in FINAL7 if n in models]
    j1 = [models[n]["j1"] for n in m7]
    j2 = [models[n]["j2"] for n in m7]
    vl = [models[n]["val_loss"] for n in m7]
    res["final7"] = {"models": m7, "spearman_j1_j2": round(spearman(j1, j2), 3),
                     "spearman_j1_valloss": round(spearman(j1, vl), 3),
                     "spearman_j2_valloss": round(spearman(j2, vl), 3),
                     "rank_j1": [m7[i] for i in np.argsort(j1)[::-1]], "rank_j2": [m7[i] for i in np.argsort(j2)[::-1]]}

    # bootstrap over prompts of the judge-2 Spearman with val loss (prompts resampled jointly for all models)
    by_mp = {}
    for i in ids:
        by_mp.setdefault(key[i]["model"], {})[key[i]["prompt_id"]] = overall(g2[i])
    prompts = sorted(set.intersection(*[set(by_mp[n]) for n in m7]))
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        ps = rng.choice(prompts, len(prompts))
        bs.append(spearman([np.mean([by_mp[n][p] for p in ps]) for n in m7], vl))
    res["final7"]["spearman_j2_valloss_boot95"] = [round(float(np.percentile(bs, 2.5)), 3),
                                                   round(float(np.percentile(bs, 97.5)), 3)]
    res["final7"]["frac_boot_rho_eq_minus1"] = round(float(np.mean(np.isclose(bs, -1.0))), 3)

    # developmental climb under judge 2, with paired sign-flip test 12M -> 100M
    res["developmental_j2"] = {n: models[n]["j2"] for n in DEV if n in models}
    res["developmental_j1"] = {n: models[n]["j1"] for n in DEV if n in models}

    def paired(a, b, n=10000):
        common = sorted(set(by_mp[a]) & set(by_mp[b]))
        d = np.array([by_mp[a][p] - by_mp[b][p] for p in common])
        null = (np.random.default_rng(1).choice([-1, 1], (n, len(d))) * d).mean(1)
        return {"a": a, "b": b, "n": len(d), "mean_diff": round(float(d.mean()), 3),
                "p_two_sided": round(float((np.abs(null) >= abs(d.mean())).mean()), 4)}

    res["paired_j2"] = [paired(a, b) for a, b in [("baseline-9m-s42", "baseline-9m-s42@12M"),
                                                  ("baseline-9m-s42@12M", "baseline-9m-s42@4M"),
                                                  ("t1-18m-modern", "baseline-9m-s42"), ("t1-9m-modern", "baseline-9m-s42"),
                                                  ("t1-18m-modern", "t1-18m"), ("baseline-9m-s42", "t1-3m")]]

    # calibration: reference stories and test-retest for judge 2
    ek = json.loads((OUT / "extra_key.json").read_text())
    e2 = json.loads((OUT / "extra_grades_judge2.json").read_text())
    e1 = json.loads((OUT / "extra_grades.json").read_text())
    ref = [i for i in e2 if ek[i]["kind"] == "reference"]
    res["reference_tinystories"] = {"j1": round(float(np.mean([overall(e1[i]) for i in ref])), 3),
                                    "j2": round(float(np.mean([overall(e2[i]) for i in ref])), 3), "n": len(ref)}
    rt = [(g2[ek[i]["orig_id"]], e2[i]) for i in e2 if ek[i]["kind"] == "retest" and ek[i]["orig_id"] in g2]
    xo = np.array([overall(p[0]) for p in rt]); yo = np.array([overall(p[1]) for p in rt])
    res["test_retest_j2"] = {"n": len(rt), "overall_pearson": round(float(np.corrcoef(xo, yo)[0, 1]), 3),
                             **{a: {"exact": round(float(np.mean([p[0][a] == p[1][a] for p in rt])), 3),
                                    "within1": round(float(np.mean([abs(p[0][a] - p[1][a]) <= 1 for p in rt])), 3)}
                                for a in AXES}}
    (OUT / "judge2_summary.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    x = [overall(g1[i]) for i in ids]; y = [overall(g2[i]) for i in ids]
    jit = np.random.default_rng(0).normal(0, 0.03, (2, len(ids)))
    ax[0].scatter(np.array(x) + jit[0], np.array(y) + jit[1], s=8, alpha=0.35)
    ax[0].plot([1, 5], [1, 5], color="grey", lw=0.8)
    ax[0].set_xlabel("judge 1 (gpt-6.3-astra) overall"); ax[0].set_ylabel("judge 2 (gpt-5.5) overall")
    ax[0].set_title(f"per story (n={len(ids)}): Pearson r = {per['overall']['pearson']:.2f}")
    names = [n for n in DEV + FINAL7[1:] if n in models]
    xx = np.arange(len(names))
    ax[1].bar(xx - 0.2, [models[n]["j1"] for n in names], 0.4, label="judge 1 (gpt-6.3-astra)")
    ax[1].bar(xx + 0.2, [models[n]["j2"] for n in names], 0.4, label="judge 2 (gpt-5.5)")
    ax[1].axhline(res["reference_tinystories"]["j1"], color="C0", ls="--", lw=0.8)
    ax[1].axhline(res["reference_tinystories"]["j2"], color="C1", ls="--", lw=0.8)
    ax[1].set_xticks(xx); ax[1].set_xticklabels([n.replace("baseline-9m-s42", "base") for n in names], rotation=45, ha="right")
    ax[1].set_ylim(0, 5); ax[1].legend(fontsize=8)
    ax[1].set_title("mean overall score per model (dashed: real TinyStories)")
    fig.tight_layout()
    fig.savefig(REPO / "results/figures/track4_judge2_agreement.png", dpi=110)
    print(json.dumps({k: res[k] for k in ("per_story", "final7", "developmental_j1", "developmental_j2",
                                          "paired_j2", "reference_tinystories", "test_retest_j2")}, indent=1))


if __name__ == "__main__":
    main()
