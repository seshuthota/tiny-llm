"""EXTENSION_PLAN Exp D.2/D.3 summary: hard-distractor auto-interp and causal neuron checks.

Inputs: results/track4/hard/hard_autointerp.json, results/track4/causal_neuron_verification.json (optional).
Output: results/track4/hard/summary.json, results/figures/track4_hard_autointerp_and_causality.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HARD = REPO / "results/track4/hard"
SETS = ["acc_random", "acc_same_domain", "acc_same_token", "acc_same_domain_shuffled_expl"]


def ci(x, n=2000):
    x = np.asarray(x, float)
    b = np.random.default_rng(0).choice(x, (n, len(x))).mean(1)
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def summarize(rows):
    out = {"n": len(rows)}
    for s in SETS:
        v = [r[s] for r in rows]
        out[s] = {"mean": round(float(np.mean(v)), 3), "ci95": ci(v)}
    tok = [r["acc_same_token"] for r in rows if r["same_token_filled"] == 0]
    out["acc_same_token_unfilled_only"] = {"n": len(tok), "mean": round(float(np.mean(tok)), 3) if tok else None,
                                           "ci95": ci(tok) if len(tok) > 1 else None}
    d = [r["acc_same_domain"] - r["acc_same_domain_shuffled_expl"] for r in rows]
    out["same_domain_minus_shuffled"] = {"mean": round(float(np.mean(d)), 3), "ci95": ci(d)}
    return out


def main() -> None:
    rows = json.loads((HARD / "hard_autointerp.json").read_text())["neurons"]
    S = {"judge": "gpt-6.3-astra", "all": summarize(rows),
         "by_kind": {k: summarize([r for r in rows if r["kind"] == k]) for k in ("python", "prose", "shared", "random")},
         "by_layer_group": {"L0-L4": summarize([r for r in rows if r["layer"] <= 4]),
                            "L5-L8": summarize([r for r in rows if 5 <= r["layer"] <= 8]),
                            "L9": summarize([r for r in rows if r["layer"] == 9])},
         "n_pure_token_detectors(same_token set had to be filled)": sum(r["same_token_filled"] > 0 for r in rows)}
    cpath = REPO / "results/track4/causal_neuron_verification.json"
    if cpath.exists():
        S["causal"] = json.loads(cpath.read_text())["summary"]
    (HARD / "summary.json").write_text(json.dumps(S, indent=1))

    fig, ax = plt.subplots(1, 3 if cpath.exists() else 2, figsize=(19 if cpath.exists() else 13, 4.8))
    kinds = ["python", "prose", "shared", "random"]
    x = np.arange(len(kinds))
    lab = {"acc_random": "random distractors", "acc_same_domain": "same-domain distractors",
           "acc_same_token": "same-token distractors", "acc_same_domain_shuffled_expl": "control: wrong explanation"}
    for i, s in enumerate(SETS):
        m = [S["by_kind"][k][s]["mean"] for k in kinds]
        e = np.array([S["by_kind"][k][s]["ci95"] for k in kinds]).T
        ax[0].bar(x + (i - 1.5) * 0.2, m, 0.2, yerr=[np.array(m) - e[0], e[1] - np.array(m)], capsize=2, label=lab[s])
    ax[0].axhline(0.5, color="grey", ls=":", lw=0.8)
    ax[0].set_xticks(x); ax[0].set_xticklabels(kinds); ax[0].set_ylim(0, 1.05)
    ax[0].set_title("held-out detection accuracy by neuron kind (chance 0.5)"); ax[0].legend(fontsize=7)
    for s in SETS:
        ax[1].plot(range(10), [np.mean([r[s] for r in rows if r["layer"] == l]) for l in range(10)], marker="o", label=lab[s])
    ax[1].axhline(0.5, color="grey", ls=":", lw=0.8)
    ax[1].set_xlabel("layer"); ax[1].set_title("detection accuracy by layer"); ax[1].legend(fontsize=7)
    if cpath.exists():
        cn = json.loads(cpath.read_text())["neurons"]
        ids = [c["id"] for c in cn]
        ax[2].bar(np.arange(len(cn)) - 0.2, [c["d_logp_promoted"] for c in cn], 0.4, label="ablate neuron")
        ax[2].bar(np.arange(len(cn)) + 0.2, [c["control_d_logp_promoted_mean"] for c in cn], 0.4, label="ablate random same-layer neuron (mean of 20)")
        ax[2].set_xticks(range(len(cn))); ax[2].set_xticklabels(ids, rotation=70, fontsize=7)
        ax[2].set_title("D.3: drop in log-prob of the neuron's promoted tokens"); ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPO / "results/figures/track4_hard_autointerp_and_causality.png", dpi=110)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
