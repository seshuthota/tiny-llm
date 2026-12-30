"""Collect the numbers shown in explainer video 5 (activation patching).

    PYTHONPATH=. .venv-gpu/bin/python scripts/videos/patching_data.py

Averages over the diagnostic pairs come from results/followups/patching_position_specific.json
(scripts/followup_patching.py, REPORT.md §2.3). The single worked example (entity_001) is run
here on the 9M baseline at 100M tokens. Writes scripts/videos/data/patching.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer

from model.config import ModelConfig
from model.transformer import TinyLM

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "scripts/videos/data/patching.json"
CATS = ["entity_tracking", "pronoun_resolution", "causal_continuation", "narrative_consistency"]


@torch.no_grad()
def main() -> None:
    pat = json.load(open(REPO / "results/followups/patching_position_specific.json"))["baseline-9m-s42"]
    pairs = json.load(open(REPO / "evaluation/diagnostics_data.json"))
    ex = next(p for p in pairs if p["id"] == "entity_001")
    pron = next(p for p in pairs if p["category"] == "pronoun_resolution")
    cfg = ModelConfig.from_dict(yaml.safe_load((REPO / "configs/tinylm_9m.yaml").read_text())["model"])
    m = TinyLM(cfg)
    sd = load_file(str(REPO / "checkpoints/developmental/tokens_0100000000.safetensors"))
    if "lm_head.weight" not in sd and cfg.tie_embeddings:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    m.load_state_dict(sd, strict=True); m.eval()
    tok = Tokenizer.from_file(str(REPO / "data/artifacts/tokenizer.json"))

    def run(prompt, t_id, d_id):
        ids = tok.encode(prompt).ids
        logits, _ = m(torch.tensor([ids]))
        lp = logits[0, -1].float().softmax(-1)
        return {"tokens": [tok.decode([i]) for i in ids], "p_target": round(float(lp[t_id]), 4),
                "p_distractor": round(float(lp[d_id]), 4),
                "logit_diff": round(float(logits[0, -1, t_id] - logits[0, -1, d_id]), 3)}

    example = {"clean": run(ex["clean_prompt"], ex["target_id"], ex["distractor_id"]),
               "corrupted": run(ex["corrupted_prompt"], ex["target_id"], ex["distractor_id"]),
               "target": ex["target"], "distractor": ex["distractor"],
               "clean_prompt": ex["clean_prompt"], "corrupted_prompt": ex["corrupted_prompt"]}
    pron_ex = {"clean": run(pron["clean_prompt"], pron["target_id"], pron["distractor_id"]),
               "corrupted": run(pron["corrupted_prompt"], pron["target_id"], pron["distractor_id"]),
               **{k: pron[k] for k in ("clean_prompt", "corrupted_prompt", "target", "distractor")}}
    print("pronoun:", {k: {kk: vv for kk, vv in pron_ex[k].items() if kk != "tokens"} for k in ("clean", "corrupted")})
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "tokens"}) for k, v in example.items()}, indent=1))
    heads_final = [[h["entity_tracking"] for h in layer] for layer in pat["heads"]["final"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        "model": "baseline-9m-s42 (9M parameters, 8 layers, 8 heads per layer, 100M tokens of TinyStories)",
        "n_layer": cfg.n_layer, "n_head": cfg.n_head,
        "example": example, "pronoun_example": pron_ex,
        "clean_ld_mean": pat["clean_ld"], "corr_ld_mean": pat["corr_ld"], "n_aligned": pat["n_aligned"],
        "resid_final": {c: [r[c] for r in pat["resid"]["final"]] for c in CATS},
        "resid_changed": {c: [r[c] for r in pat["resid"]["changed"]] for c in CATS},
        "mlp": {w: [r["overall"] for r in pat["mlp"][w]] for w in ("all", "changed", "final")},
        "legacy_mlp_all_positions": pat["legacy_mlp_all_positions"],
        "heads_final_entity": heads_final,
    }, open(OUT, "w"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
