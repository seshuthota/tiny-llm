"""Collect the numbers shown in explainer video 6 (same prompt, 4M -> 100M tokens).

    .venv-gpu/bin/python scripts/videos/story_data.py

Reads results/track4/ (blinded stories, key, grades from both judges, summaries) and
results/developmental_eval.jsonl (baseline loss and diagnostic accuracy), REPORT.md §2.1, §5.
Writes scripts/videos/data/story.json.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
T4 = REPO / "results/track4"
OUT = REPO / "scripts/videos/data/story.json"
MODELS = ["baseline-9m-s42@4M", "baseline-9m-s42@12M", "baseline-9m-s42@50M", "baseline-9m-s42"]
AXES = ["grammar", "coherence", "consistency", "creativity"]
PROMPT_ID = 2  # the prompt with the clearest change (chosen for clarity, not typical; the video says so)


def main() -> None:
    key = json.load(open(T4 / "stories_key.json"))
    g1 = json.load(open(T4 / "story_grades.json"))
    stories = {json.loads(l)["id"]: json.loads(l) for l in open(T4 / "stories_blinded.jsonl")}
    s1 = json.load(open(T4 / "summary.json"))
    s2 = json.load(open(T4 / "judge2_summary.json"))
    ex = {}
    for sid, v in key.items():
        if v["model"] in MODELS and v["prompt_id"] == PROMPT_ID:
            ex[v["model"]] = {"story": stories[sid]["story"], "prompt": stories[sid]["prompt"],
                              "grades": g1[sid], "mean": sum(g1[sid].values()) / 4}
    dev = [json.loads(l) for l in open(REPO / "results/developmental_eval.jsonl") if l.strip()]
    def nearest(tokens):
        r = min(dev, key=lambda r: abs(r["tokens_seen"] - tokens))
        return {"tokens": r["tokens_seen"], "val_loss": r["val_loss"], "diag_acc": r["diagnostics"]["clean"]["accuracy"]}
    curve = [{"tokens": r["tokens_seen"], "val_loss": r["val_loss"], "diag_acc": r["diagnostics"]["clean"]["accuracy"]} for r in dev]
    judged = {m: {"tokens": s1["models"][m]["tokens"], "overall": s1["models"][m]["overall"],
                  **{a: s1["models"][m][a] for a in AXES}} for m in MODELS}
    judged2 = {m: s2["models"][m]["j2"] for m in MODELS}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        "models": MODELS, "example": ex, "curve": curve,
        "at": {m: nearest(judged[m]["tokens"]) for m in MODELS},
        "judged": judged, "judged2": judged2,
        "reference": s1["reference_tinystories"], "judge": s1["judge"], "n_prompts": 50,
    }, open(OUT, "w"))
    print(json.dumps({"judged": {m: judged[m]["overall"] for m in MODELS}, "judged2": judged2,
                      "at": {m: nearest(judged[m]["tokens"]) for m in MODELS}}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
