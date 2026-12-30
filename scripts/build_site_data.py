"""Extract compact chart data from results/ into docs/data.js and copy figures.

Usage: python scripts/build_site_data.py
"""
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
CATS = ["entity_tracking", "pronoun_resolution", "causal_continuation", "narrative_consistency"]


def load(p):
    return json.load(open(REPO / p))


def jsonl(p):
    return [json.loads(l) for l in open(REPO / p) if l.strip()]


def r(x, n=4):
    return None if x is None else round(float(x), n)


def main():
    data = {}

    # Track 1 summary table
    data["track1"] = [
        {
            "name": m["name"], "params": m["params"], "tokens": m["tokens"],
            "val_loss": r(m["val_loss"]), "diag": r(m["diag_overall_acc"]),
            "entity": r(m["diag_entity_acc"]),
            "by_cat": {c: r(v["accuracy"] if isinstance(v, dict) else v) for c, v in m["diag_by_category"].items()},
        }
        for m in load("results/track1_comparison.json")
    ]

    # Baseline developmental curve
    dev = []
    for row in jsonl("results/developmental_eval.jsonl"):
        cl = row["diagnostics"]["clean"]
        dev.append({
            "tokens": row["tokens_seen"], "val_loss": r(row["val_loss"]), "acc": r(cl["accuracy"]),
            **{c: r(cl["by_category"][c]["accuracy"]) for c in CATS},
        })
    data["baseline_dev"] = sorted(dev, key=lambda d: d["tokens"])

    # Natural-text copying over checkpoints, all models
    nat = load("results/followups/natural_text_copying.json")
    data["copying"] = {
        name: [{"tokens": c["tokens"], "order_gain": r(c["order_gain"]), "copy_gain": r(c["copy_gain"]),
                "nat_attn": r(c["nat_induction_max"]), "rand_attn": r(c["rand_induction_max"]),
                "loss_repeat": r(c["loss_repeat"]), "loss_bag": r(c["loss_bag"]), "loss_fresh": r(c["loss_fresh"])}
               for c in rows]
        for name, rows in nat.items()
    }

    # Position-specific patching: per-layer resid + MLP, and final-position head grids
    pat = load("results/followups/patching_position_specific.json")
    data["patching"] = {}
    for name, p in pat.items():
        data["patching"][name] = {
            "n_aligned": p["n_aligned"],
            "resid_changed": [{c: r(l[c]) for c in CATS} for l in p["resid"]["changed"]],
            "resid_final": [{c: r(l[c]) for c in CATS} for l in p["resid"]["final"]],
            "mlp_all": [r(l["overall"]) for l in p["mlp"]["all"]],
            "mlp_changed": [r(l["overall"]) for l in p["mlp"]["changed"]],
            "mlp_final": [r(l["overall"]) for l in p["mlp"]["final"]],
            "heads_final": {c: [[r(h[c], 3) for h in layer] for layer in p["heads"]["final"]] for c in CATS},
        }

    # Backup-head test
    bk = load("results/followups/backup_head_test.json")
    data["backup"] = {
        name: {c: {"H1": v["H1"], "H1_restore": v["H1_patch_restoration"], "H2": v["H2"],
                   "ld": v["baseline"]["ld_mean"], "acc": v["baseline"]["acc"],
                   "ld_drop_H1": v["ablate_H1"]["ld_drop"], "removed_direct_H1": v["ablate_H1"]["removed_direct"],
                   "others_change_H1": v["ablate_H1"]["other_heads_dla_change"],
                   "acc_H1": v["ablate_H1"]["acc"], "superadd": v["superadditivity"]}
               for c, v in cats.items()}
        for name, cats in bk.items()
    }

    # Track 3
    data["grok"] = [{k: row.get(k) for k in ("step", "train_acc", "val_acc", "fourier_top5_frac")}
                    for row in jsonl("results_track3/grokking_mod97/metrics.jsonl")]
    data["fourier_ablation"] = load("results_track3/fourier_ablation.json")
    data["depth_sweep"] = load("results_track3/depth_sweep.json")["runs"]
    data["fresh"] = {}
    for s in (42, 43):
        f30 = REPO / f"results_track3/fresh_data_30k_s{s}.json"
        d = load(f30.relative_to(REPO) if f30.exists() else f"results_track3/fresh_data_s{s}.json")
        data["fresh"][s] = [{"step": h["step"], "val_acc": h["val_acc"],
                             "by_depth": {k: v["acc"] for k, v in h["val_acc_by_dependency_depth"].items()}}
                            for h in d["history"]]

    # Track 2 (24M, 3-domain DiLoCo)
    t2p = REPO / "results/track2/track2_eval.json"
    if t2p.exists():
        t2 = json.load(open(t2p))
        mod = t2["code_vs_prose_modularity"]
        data["track2"] = {
            "params": t2["num_parameters"],
            "dev": [{"round": r["round_id"], "tokens": r["tokens"],
                     "loss": {k: v["loss"] for k, v in r["domains"].items()},
                     "rand_attn": r["induction"]["max_induction"], "rand_head": r["induction"]["top_induction_head"],
                     "copy_acc": r["induction"]["copy_acc"], "prev_tok": r["induction"]["max_prev_token"],
                     "nat": {k: {f: v[f] for f in ("order_gain", "copy_gain", "max_induction", "loss_repeat", "loss_bag", "loss_fresh")}
                             for k, v in r["natural_induction"].items()}}
                    for r in t2["developmental"]],
            "modularity": mod["per_layer_mlp"],
            "top_python_neurons": mod["top_python_neurons"][:5],
            "top_prose_neurons": mod["top_prose_neurons"][:5],
            "generations": t2["generations"],
        }
        mp = REPO / "runs/tinylm-25m-diloco/results_25m/diloco_metrics.jsonl"
        if mp.exists():
            data["track2"]["outer"] = [{"round": m["round_id"], "tokens": m["total_tokens"], "loss": r(m["avg_worker_loss"]),
                                        "delta_norm": r(m["delta_norm"])} for m in jsonl(mp.relative_to(REPO))]
        elif (DOCS / "data.js").exists():  # keep previously extracted outer-loop curve if the run dir is absent
            prev = json.loads((DOCS / "data.js").read_text()[len("window.DATA = "):-2])
            if "outer" in prev.get("track2", {}):
                data["track2"]["outer"] = prev["track2"]["outer"]

    fp = REPO / "results/track2/followups.json"
    if fp.exists() and "track2" in data:
        f = json.load(open(fp))
        data["track2"]["ablation"] = [
            {"name": k, "heads": v["heads"], "order_gain": {d: x["order_gain"] for d, x in v["natural"].items()},
             "val_loss": v["val_loss"], "rand_copy": v["random_copy_64"]["copy_gain"]}
            for k, v in f["ablation"].items()]
        data["track2"]["rand_sweep"] = [
            {k: r[k] for k in ("round", "tokens", "dist", "seg_len", "n_rep", "copy_gain", "acc_last", "acc_last_fresh",
                               "median_rank_last", "median_rank_last_fresh", "max_induction")}
            for r in f["random_copy_sweep"]]
    rp = REPO / "results/followups/random_copy_by_loss.json"
    if rp.exists():
        data["rand_copy_all"] = {
            name: [{k: r[k] for k in ("dist", "seg_len", "copy_gain", "acc_last", "top5_last", "median_rank_last", "median_rank_last_fresh")}
                   for r in v["rows"]]
            for name, v in json.load(open(rp)).items()}

    t4 = REPO / "results/track4/summary.json"
    if t4.exists():
        sm = json.load(open(t4))
        data["track4"] = {"models": sm["models"], "reference": sm.get("reference_tinystories"),
                          "retest": sm.get("test_retest"), "neurons_summary": sm.get("neurons"),
                          "comparisons": sm["paired_comparisons_overall"],
                          "neurons": json.load(open(REPO / "results/track4/neuron_labels.json"))}
        stories = {json.loads(l)["id"]: json.loads(l) for l in open(REPO / "results/track4/stories_blinded.jsonl")}
        key = json.load(open(REPO / "results/track4/stories_key.json"))
        grades = json.load(open(REPO / "results/track4/story_grades.json"))
        ex = []  # one example per model for prompt 0
        for sid, k in key.items():
            if k["prompt_id"] == 3:
                ex.append({"model": k["model"], "story": stories[sid]["story"], "grades": grades.get(sid)})
        data["track4"]["examples"] = ex

    DOCS.mkdir(exist_ok=True)
    (DOCS / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    figs = DOCS / "figures"
    figs.mkdir(exist_ok=True)
    for d in ("results/figures", "results/track2/figures", "results_track3/figures"):
        for f in (REPO / d).glob("*.png"):
            shutil.copy2(f, figs / f.name)
    print("wrote", DOCS / "data.js", (DOCS / "data.js").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
