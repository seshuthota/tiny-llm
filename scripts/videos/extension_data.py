"""Collect the numbers shown in explainer videos 2 (Python) and 3 (DiLoCo).

    .venv-gpu/bin/python scripts/videos/extension_data.py

Reads existing results only (REPORT.md §4, §6): results/extension/*,
results/track2/track2_eval.json, configs/tinylm_25m_diloco.yaml.
Writes scripts/videos/data/extension.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
EXT = REPO / "results/extension"
OUT = REPO / "scripts/videos/data/extension.json"
RUNS = ["local-24m-py20-s42", "local-24m-py20-s43", "local-24m-py0-s42", "local-24m-py0-s43"]
DOMS = ("cosmopedia", "fineweb", "python")


def curves(eval_json: Path) -> dict:
    dev = json.load(open(eval_json))["developmental"]
    out = {"tokens": [], "loss": {d: [] for d in DOMS}, "order_gain": {d: [] for d in DOMS}, "random_induction": []}
    for r in dev:
        out["tokens"].append(r["tokens"])
        for d in DOMS:
            out["loss"][d].append(r["domains"][d]["loss"])
            out["order_gain"][d].append(r["natural_induction"][d]["order_gain"])
        out["random_induction"].append(r["induction"]["max_induction"])
    out["order_gain"]["prose"] = [(a + b) / 2 for a, b in zip(out["order_gain"]["cosmopedia"], out["order_gain"]["fineweb"])]
    return out


def main() -> None:
    summ = json.load(open(EXT / "summary.json"))
    runs = {}
    for r in RUNS:
        s = summ["exp_b"]["runs"][r]
        runs[r] = {
            "arm": s["arm"],
            "curves": curves(EXT / r / "b360/track2_eval.json"),
            "tokens_to_0.3": s["tokens_prose_order_gain_ge_0.3"],
            "final_prose_order_gain": s["final_order_gain"]["prose"],
            "top_heads": [h for h, _ in s["top_induction_heads"]],
            "removed": s["ablation_top3"]["order_gain_removed_frac"],
            "random3_removed": s["ablation_top3"]["random3_order_gain_removed_frac"],
            "copy_top1_S32": s["random_copy_S32_uniform"]["acc_last"],
        }
    syn = summ["exp_a"]["python_syntax"]
    def example(run, fn="reverse_string"):
        e = json.load(open(EXT / f"python_syntax_{run}.json"))[f"{run}@359989248"]["examples"]
        x = next(x for x in e if fn in x["prompt"])
        return {"prompt": x["prompt"], "body": x["body"], "parsed": x["parsed"]}
    cfg = yaml.safe_load((REPO / "configs/tinylm_25m_diloco.yaml").read_text())
    dl = cfg["diloco"]
    tpu = cfg["training"]["tokens_per_update"]
    t2 = curves(REPO / "results/track2/track2_eval.json")
    t2_ind = json.load(open(REPO / "results/track2/track2_eval.json"))["developmental"][-1]["induction"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        "runs": runs,
        "verdict": summ["exp_b"]["verdict"],
        "parse_rate": {r: syn[f"{r}@359989248"]["ast_parse_rate"] for r in RUNS},
        "closed_rate": {r: syn[f"{r}@359989248"]["function_closed_rate"] for r in RUNS},
        "examples": {"py20": example("local-24m-py20-s42"), "py0": example("local-24m-py0-s42")},
        "track2": {"curves": t2, "copy_top1_final": t2_ind["copy_acc"],
                   "parse_rate": syn["track2-diloco@360448000"]["ast_parse_rate"]},
        "diloco": {"workers": dl["num_workers"], "inner_steps": dl["inner_steps"], "rounds": dl["total_outer_rounds"],
                   "outer_lr": dl["outer_lr"], "outer_momentum": dl["outer_momentum"], "tokens_per_update": tpu,
                   "tokens_per_round": dl["num_workers"] * dl["inner_steps"] * tpu},
        "adamw_steps_360M": round(360e6 / tpu),
    }, open(OUT, "w"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
