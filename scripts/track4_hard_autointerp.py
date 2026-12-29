"""EXTENSION_PLAN Exp D.2: hard-distractor auto-interpretability on 160 Track 2 neurons.

Input: results/track4/hard/neuron_contexts_hard.json (scripts/track4_hard_prepare.py).
Judge: gpt-6.3-astra on the Maritime LLM gateway, via scripts/track4_judge.py (same prompts, same stateless calls,
model id checked on every reply, every reply cached in results/track4/hard/raw/).

Per neuron: one explanation from the 15 top split-B contexts, then held-out detection (5 top + 5 distractors,
pick the 5 strong ones; chance 0.5) on three distractor sets: random, same_domain, same_token. Control: the
same_domain set scored with a *different* neuron's explanation (shuffled-explanation chance level).

Usage: python scripts/track4_hard_autointerp.py --agent <agent-id> [--limit N] [--budget-cents C]
Output: results/track4/hard/hard_autointerp.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import track4_judge as J  # noqa: E402

HARD = REPO / "results/track4/hard"
SETS = ("random", "same_domain", "same_token")


def detect(agent, key, expl, items, budget, state):
    k = sum(h["label"] for h in items)
    hs = "\n".join(f"{i + 1}. {h['text']!r}" for i, h in enumerate(items))

    def ok(p, n_h=len(items)):
        assert isinstance(p, dict) and 0 < len(set(int(i) for i in p["strong"])) < n_h
        assert all(1 <= int(i) <= n_h for i in p["strong"])

    det = J.cached_call(agent, key, J.DETECT_PROMPT.format(explanation=expl, n=len(items), k=k, snippets=hs),
                        ok, budget, state)
    picked = {int(i) - 1 for i in det["strong"]}
    return sum(1 for i, h in enumerate(items) if (i in picked) == bool(h["label"])) / len(items)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--budget-cents", type=float, required=True)
    ap.add_argument("--reverse", action="store_true", help="process neurons last-first (a second parallel worker)")
    args = ap.parse_args()
    J.MODEL = args.model
    J.RAW = HARD / "raw"
    J.RAW.mkdir(parents=True, exist_ok=True)
    neurons = json.loads((HARD / "neuron_contexts_hard.json").read_text())["neurons"]
    if args.limit:
        neurons = neurons[:args.limit]
    state = {"calls": 0, "cost": None}

    expl = {}
    for n in neurons:
        snips = "\n".join(f"- {c['text']!r}  (act {c['activation']})" for c in n["explain_contexts"])

        def ok_ex(p):
            assert isinstance(p, dict) and isinstance(p["explanation"], str) and p["explanation"].strip()

        expl[n["id"]] = J.cached_call(args.agent, f"explain_{n['id']}", J.EXPLAIN_PROMPT.format(snippets=snips),
                                      ok_ex, args.budget_cents, state)["explanation"]

    ids = [n["id"] for n in neurons]
    out = []
    order = list(enumerate(neurons))
    if args.reverse:
        order = order[::-1]
    for i, n in order:
        rec = {k: n[k] for k in ("id", "layer", "neuron", "kind", "cohens_d", "main_domain")}
        rec["explanation"] = expl[n["id"]]
        for s in SETS:
            rec[f"acc_{s}"] = detect(args.agent, f"detect_{s}_{n['id']}", expl[n["id"]], n["holdout"][s]["items"],
                                     args.budget_cents, state)
        rec["same_token_filled"] = n["holdout"]["same_token"]["n_filled_from_same_domain"]
        other = ids[(i + len(ids) // 2 + 1) % len(ids)]  # a fixed, different neuron's explanation
        rec["control_explanation_from"] = other
        rec["acc_same_domain_shuffled_expl"] = detect(args.agent, f"detect_shuf_{n['id']}", expl[other],
                                                      n["holdout"]["same_domain"]["items"], args.budget_cents, state)
        out.append(rec)
        print(f"{n['id']:9s} {n['kind']:7s} rand={rec['acc_random']:.1f} dom={rec['acc_same_domain']:.1f} "
              f"tok={rec['acc_same_token']:.1f}{'*' if rec['same_token_filled'] else ' '} "
              f"shuf={rec['acc_same_domain_shuffled_expl']:.1f}  {rec['explanation']}", flush=True)
    out.sort(key=lambda r: ids.index(r["id"]))
    if args.reverse:
        print("reverse worker done (final json is written by a forward pass)", flush=True)
        return
    (HARD / "hard_autointerp.json").write_text(json.dumps({"model": args.model, "neurons": out}, indent=1))
    print(f"new calls: {state['calls']}; account LLM cost now {J.llm_cost_cents():.1f} cents", flush=True)


if __name__ == "__main__":
    main()
